"""Compare the ten recovered gross USD strategies with the S&P 60/40 total-return index.

Run this file in the paper's QIS replay environment. The default reads the private daily
benchmark snapshot. Pass --benchmark-file for a Bloomberg PX_LAST archive with columns
date and SPTGGUT Index, or run --fetch in the bbg-fetch environment to refresh the snapshot.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
NAV_FILE = HERE / "recovered_history" / "daily_indices.csv"
TICKER = "SPTGGUT Index"
BENCHMARK = "60/40"
BENCHMARK_FILE = HERE / ".market_cache" / "SPTGGUT_Index_PX_LAST.csv"
OUTPUT = HERE.parent / "paper" / "figures" / "multi_asset_factsheet.pdf"
SERIES = {"low_60": "BRC 60", "medium_70": "BRC 70", "high_80": "BRC 80",
          "maturity_70": "BRC 70M", "accumulator_low": "Acc 0.5x",
          "accumulator_medium": "Acc 1.0x", "accumulator_high": "Acc 1.5x",
          "decumulator_low": "Dec 0.5x", "decumulator_medium": "Dec 1.0x",
          "decumulator_high": "Dec 1.5x"}


def strategy_panel():
    history = pd.read_csv(NAV_FILE, usecols=["date", "series", "nav", "nav_reconstructed"],
                          parse_dates=["date"])
    if set(history["series"]) != set(SERIES):
        raise ValueError("Unexpected strategy universe in the recovered history")
    prices = history.pivot(index="date", columns="series", values="nav")[list(SERIES)]
    if not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        raise ValueError("Missing or non-positive recovered strategy NAV")
    flags = history.pivot(index="date", columns="series", values="nav_reconstructed")[list(SERIES)]
    if flags.isna().any().any() or not flags.dtypes.eq(bool).all():
        raise ValueError("Missing or invalid recovery flags")
    return prices.rename(columns=SERIES), flags


def fetch_benchmark(path, sessions):
    """Cache unfilled, as-published daily Bloomberg total-return index levels."""
    import bbg_fetch as bbg

    try:
        frame = bbg.bdh(TICKER, "PX_LAST", start_date=sessions[0], end_date=sessions[-1])
    finally:
        bbg.disconnect()
    levels = frame[(TICKER, "PX_LAST")].dropna().sort_index().rename(TICKER)
    if not levels.index.is_unique or not np.isfinite(levels).all() or (levels <= 0).any():
        raise ValueError("Invalid Bloomberg benchmark levels")
    if not sessions[[0, -1]].isin(levels.index).all():
        raise ValueError("Bloomberg benchmark does not cover both strategy endpoints")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".partial.csv")
    levels.to_csv(pending, index_label="date")
    pending.replace(path)
    print(f"Cached {len(levels):,} {TICKER} PX_LAST observations in {path}")


def build_factsheet(path, output, prices, flags):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import qis

    benchmark = pd.read_csv(path, usecols=["date", TICKER],
                            parse_dates=["date"], index_col="date")[TICKER].dropna().sort_index()
    if (not benchmark.index.is_unique or not np.isfinite(benchmark).all()
            or (benchmark <= 0).any()):
        raise ValueError("Invalid benchmark cache")
    levels = benchmark.reindex(prices.index).dropna()
    if levels.empty:
        raise ValueError("Benchmark and strategies have no common observations")
    internal_gaps = prices.loc[levels.index[0]:levels.index[-1]].index.difference(levels.index)
    flags = flags.loc[levels.index]
    panel = prices.loc[levels.index].copy()
    panel.insert(0, BENCHMARK, levels)
    period = qis.TimePeriod(panel.index[0], panel.index[-1])
    options = qis.fetch_default_report_kwargs(time_period=period,
                                              reporting_frequency=qis.ReportingFrequency.WEEKLY,
                                              add_rates_data=False)
    options.update(figsize=(17, 21), fontsize=7, table_fontsize=6)
    title = ("Structured-product strategies and the USD 60/40 benchmark\n"
             f"{panel.index[0]:%d %b %Y} to {panel.index[-1]:%d %b %Y}   |   "
             "S&P Target Risk Balanced Total Return (SPTGGUT Index)")
    fig = qis.generate_multi_asset_factsheet(prices=panel, benchmark=BENCHMARK, time_period=period,
                                             factsheet_name=title, **options)
    fig.suptitle(title, fontsize=13, color="#18344b", fontweight="semibold")
    fig.get_layout_engine().set(rect=(0, 0.035, 1, 0.965))
    nav_axis = fig.axes[0]
    recovery_dates = flags.index[flags.any(axis=1)]
    nav_axis.plot(recovery_dates, np.full(len(recovery_dates), 0.01), transform=nav_axis.get_xaxis_transform(),
                  linestyle="none", marker="|", markersize=2.8, markeredgewidth=0.35,
                  color="#303030", alpha=0.65)
    coverage = f"{len(panel):,} common closes"
    if len(internal_gaps):
        coverage += f", omitting {len(internal_gaps)} interior date" + ("s" if len(internal_gaps) != 1 else "")
    fig.text(0.015, 0.017,
             "BRC labels give continuous knock-in barriers (%). 70M observes at maturity. "
             "Acc and Dec are the accumulator and decumulator overlays. Multiples give base notional per dollar of capital.\n"
             f"Gross simulated USD NAVs with zero interest on cash. Ticks below the NAVs mark dates with any recovered close "
             f"({flags.sum().sum():,} of {flags.size:,} strategy marks flagged in daily_indices.csv).\n"
             f"Benchmark levels from Bloomberg PX_LAST. Comparison uses {coverage}. "
             "First and last calendar-year returns cover partial years.", fontsize=8, va="center")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Title": "Structured-product strategies and the USD 60/40 benchmark"})
    plt.close(fig)
    print(f"{len(panel):,} common closes; benchmark {levels.iloc[0]:.4f} to {levels.iloc[-1]:.4f}")
    print("Excluded interior dates:", internal_gaps.strftime("%Y-%m-%d").tolist())
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Refresh the private Bloomberg cache only")
    parser.add_argument("--benchmark-file", type=Path, default=BENCHMARK_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    navs, reconstructed = strategy_panel()
    if args.fetch:
        fetch_benchmark(args.benchmark_file, navs.index)
    else:
        build_factsheet(args.benchmark_file, args.output, navs, reconstructed)
