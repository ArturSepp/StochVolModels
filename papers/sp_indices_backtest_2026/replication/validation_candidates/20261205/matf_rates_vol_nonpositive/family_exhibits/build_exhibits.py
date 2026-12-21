"""Build the rolling family exhibits from the verified short-only annual MATF fits."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

FACTORS = {
    "Equity": "Global equity",
    "Rates Vol": "Rates volatility",
    "Rates": "Rates (duration)",
    "Credit IG": "Investment-grade credit",
    "Credit HY": "High-yield credit",
    "Credit EM": "Emerging-market credit",
    "Carry FX": "FX carry",
    "Inflation": "Inflation",
    "Commodities": "Commodities",
    "Fx": "FX",
}
FAMILIES = {
    "BRC": ("Barrier reverse convertibles", 4),
    "Accumulator": ("Accumulators", 3),
    "Decumulator": ("Decumulators", 3),
}
METRICS = [*FACTORS, "Private Equity", "train_r2", "stat_alpha_60", "stat_alpha_120"]
BLUE, COPPER, INK, GRAY, GRID = "#165678", "#ad562b", "#162e3e", "#47616e", "#dbe3e5"
STYLES = {120: dict(color=BLUE, ls="-", lw=2.0), 60: dict(color=COPPER, ls=(0, (3, 2)), lw=1.65)}
YEARS = list(range(2016, 2027))


def summarize(source):
    receipt = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    path = source / "annual_estimates.csv"
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == receipt["results_sha256"]
    frame = pd.read_csv(path, float_precision="round_trip", parse_dates=["fit_date", "anchor_date"])
    assert receipt["cma_alpha_span"]["ME"] == receipt["primary_beta_span_months"] == 120
    assert frame["Rates Vol"].le(0).all() and frame["Private Equity"].eq(0).all()
    assert frame["rates_vol_rule"].eq("nonpositive").all()
    assert frame["stat_alpha_120"].equals(frame["stat_alpha_cma"])
    assert np.isfinite(frame[METRICS]).all().all()
    assert frame["fit_date"].dt.month.eq(12).all()
    assert (frame["holding_year"] == frame["fit_date"].dt.year + 1).all()
    assert not frame.duplicated(["series", "holding_year", "beta_span"]).any()
    grouped = frame.groupby(["family", "holding_year", "beta_span"], sort=True)
    assert grouped[["months_fit", "fit_date", "anchor_date"]].nunique().eq(1).all().all()
    assert len(grouped) == 66 and set(frame["family"]) == set(FAMILIES)
    result = grouped[METRICS].mean().join(grouped["series"].nunique().rename("n_indices"))
    result = result.join(grouped[["fit_date", "anchor_date", "months_fit"]].first()).reset_index()
    for family, (_, n) in FAMILIES.items():
        rows = result[result["family"].eq(family)]
        assert rows["n_indices"].eq(n).all()
        assert set(rows["holding_year"]) == set(YEARS)
        assert set(rows["beta_span"]) == {60, 120}
        assert rows.groupby("holding_year")[["anchor_date", "fit_date"]].nunique().eq(1).all().all()
    return result


def bounds(values, include_zero=False):
    lo, hi = float(np.min(values)), float(np.max(values))
    if include_zero:
        lo, hi = min(0.0, lo), max(0.0, hi)
    pad = max((hi - lo) * .11, 1e-7)
    return lo - pad, hi + pad


def format_axis(ax, title, limits, percent=False):
    ax.set_title(title, loc="left", fontsize=10.7, fontweight="semibold", pad=7, color=INK)
    ax.set_xlim(2015.8, 2026.2)
    ax.set_ylim(*limits)
    ax.set_xticks([2016, 2021, 2026])
    ax.tick_params(axis="both", labelsize=8.4, length=0, pad=3, colors=GRAY)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1 if limits[1]-limits[0]<.30 else 0))
    else:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.2f}"))
    ax.grid(axis="y", color=GRID, lw=.7)
    if limits[0] < 0 < limits[1]:
        ax.axhline(0, color="#aabac1", lw=.8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_series(ax, years, values, span):
    ax.plot(years, values, zorder=3 if span == 60 else 2, **STYLES[span])


def make_figure(annual, family, title, count):
    rows = annual[annual.family.eq(family)]
    by_span = {span: rows[rows.beta_span.eq(span)].sort_values("holding_year") for span in STYLES}
    fig = plt.figure(figsize=(12.8, 8.5), facecolor="white")
    fig.text(.059, .94, title, color=INK, fontsize=23, weight="semibold")
    fig.text(.06, .902, f"Equal-weight mean of {count} indices   /   December fits for holding years 2016–2026",
             color=GRAY, fontsize=11)
    handles = [Line2D([], [], label=label, **STYLES[span]) for span, label in [(120,"120-month span · CMA default"),(60,"60-month span")]]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.052,.876), ncol=2,
               frameon=False, handlelength=3.5, columnspacing=2.3, fontsize=10)
    top = fig.add_gridspec(1, 3, left=.066, right=.974, top=.772, bottom=.565, wspace=.28)
    r2_axis = fig.add_subplot(top[0,0])
    format_axis(r2_axis, "In-sample R²  ·  by beta span", (.35,.85), percent=True)
    for span, subset in by_span.items():
        plot_series(r2_axis, subset.holding_year, subset.train_r2, span)
    alpha_bounds = bounds(rows[["stat_alpha_120","stat_alpha_60"]].to_numpy(), include_zero=True)
    for column, beta_span in enumerate([120, 60], start=1):
        ax = fig.add_subplot(top[0,column])
        format_axis(ax, f"Annual alpha  ·  {beta_span}-month betas", alpha_bounds, percent=True)
        for alpha_span in STYLES:
            subset = by_span[beta_span]
            plot_series(ax, subset.holding_year, subset[f"stat_alpha_{alpha_span}"], alpha_span)

    fig.text(.06, .475, "Factor loadings", color=INK, fontsize=15, weight="semibold")
    fig.text(.217,.477,"Factors with a nonzero estimate in either span. Each factor uses the same scale across families.",
             fontsize=9.5, color=GRAY)
    bottom = fig.add_gridspec(2, 5, left=.065, right=.976, top=.411, bottom=.125, wspace=.43, hspace=.89)
    active = [factor for factor in FACTORS if rows[factor].ne(0).any()]
    for j, factor in enumerate(active):
        ax = fig.add_subplot(bottom[j//5,j%5])
        format_axis(ax, FACTORS[factor], bounds(annual[factor], include_zero=True))
        for span, subset in by_span.items():
            plot_series(ax, subset.holding_year, subset[factor], span)
    fig.text(.06,.050,"Statistics use monthly USD excess log returns. Alpha is annualised. Rates volatility β ≤ 0, private equity β = 0.",
             color=GRAY, fontsize=9)
    fig.text(.06,.024,"Cash-backed indices with a 2% issuance fee and estimated six-month Nikkei quotes.", color=GRAY, fontsize=9)
    return fig


def create(source, out):
    annual = summarize(source)
    out.mkdir(parents=True, exist_ok=True)
    annual.to_csv(out / "rolling_family_estimates.csv", index=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.axisbelow":True,
                         "text.color":INK,"axes.unicode_minus":True})
    with PdfPages(out / "rolling_matf_by_family.pdf") as pdf:
        for family, (title, count) in FAMILIES.items():
            fig = make_figure(annual, family, title, count)
            pdf.savefig(fig)
            fig.savefig(out / f"rolling_{family.lower()}.png", dpi=155, facecolor="white")
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    create(args.source, args.out)
