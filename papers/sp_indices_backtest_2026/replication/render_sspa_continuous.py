"""Render the paper's continuous 70% BRC comparison on observed SSPA USD closes."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Archive checksum differs for {path.name}")


def get_levels(replication):
    archive = replication / "validation_candidates/20261205/sspa_usd"
    receipt = json.loads((archive / "manifest.json").read_text())
    source_hashes = receipt["source_paths_relative_to_replication"]
    daily = "validation_candidates/20261203/embedded_fee_2pct/estimated_6m/daily.parquet"
    market = ".market_cache/market.csv"
    for name in (daily, market):
        verify(replication / name, source_hashes[name])
    verify(archive / "comparison.csv", receipt["output_sha256"]["comparison.csv"])
    comparisons = pd.read_csv(archive / "comparison.csv", float_precision="round_trip")
    series_filter = "series=='medium_70' and basis=='cash_backed' and composition=='individual'"
    paper_window = comparisons.query(series_filter + " and window=='paper'")
    row, = paper_window.query("scenario=='estimated_6m'").itertuples()
    frozen, = paper_window.query("scenario=='baseline'").itertuples()
    assert (row.first, row.last, row.common_closes, row.adjacent_pairs, row.sspa_total) == (
        frozen.first, frozen.last, frozen.common_closes, frozen.adjacent_pairs, frozen.sspa_total)
    records = pd.read_parquet(replication / daily, columns=["series", "basis", "composition", "date", "nav"])
    nav = records.query(series_filter).set_index("date").sort_index().nav.loc[row.first:row.last]
    benchmark = pd.read_csv(replication / market, usecols=["date", "SSPA"],
                            parse_dates=["date"], index_col="date").SSPA.dropna()
    if not nav.index.is_unique or not benchmark.index.is_unique:
        raise ValueError("Duplicate closing dates")
    levels = pd.concat([nav.rename("brc"), benchmark.rename("sspa")], axis=1, join="inner")
    assert levels.index.is_monotonic_increasing and levels.notna().all().all()
    assert levels.gt(0).all().all()
    assert levels.index[[0,-1]].tolist() == [pd.Timestamp(row.first), pd.Timestamp(row.last)]
    positions = nav.index.get_indexer(levels.index)
    adjacent = levels.index[1:][np.diff(positions) == 1]
    returns = levels.pct_change(fill_method=None).loc[adjacent]
    total = levels.iloc[-1] / levels.iloc[0] - 1
    error = (returns.brc - returns.sspa).std(ddof=1) * np.sqrt(252)
    correlation = returns.brc.corr(returns.sspa)
    assert len(levels) == row.common_closes and len(adjacent) == row.adjacent_pairs
    np.testing.assert_allclose([total.brc,total.sspa,error,correlation],
                               [row.issue_total,row.sspa_total,row.issue_tracking_error,row.issue_correlation],
                               atol=1e-12, rtol=0)
    stats = {"Brc": f"{100*total.brc:.2f}", "Market": f"{100*total.sspa:.2f}",
             "Gap": f"{100*(total.brc-total.sspa):.2f}", "TE": f"{100*error:.2f}",
             "Corr": f"{correlation:.3f}", "Pairs": str(len(adjacent)), "Closes": str(len(levels))}
    stats.update({"AnnualFeeGap": f"{row.both_gap_pp:.2f}",
                  "FrozenGap": f"{frozen.issue_gap_pp:.2f}",
                  "FrozenCash": f"{100*frozen.mean_opening_cash_weight:.0f}"})
    return levels.div(levels.iloc[0]).mul(100), stats


def render(replication, paper):
    levels, stats = get_levels(replication)
    commands = [r"\newcommand{\continuousSspa" + key + "}{" + value + "}" for key, value in stats.items()]
    (paper / "sspa_continuous_stats.tex").write_text("\n".join(commands) + "\n", encoding="utf-8")
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.15, 2.65), layout="constrained")
    ax.plot(levels.index, levels.brc, color="#165678", linewidth=1.6, label="70% continuous-barrier BRC")
    ax.plot(levels.index, levels.sspa, color="#a8512c", linewidth=1.4, linestyle="--", label="SSPA BRC USD")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_ylabel("USD index level (start = 100)", fontsize=9)
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.grid(axis="y", linewidth=.55, color="#d7e0e4")
    ax.set_axisbelow(True)
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.margins(x=.005, y=.09)
    fig.savefig(paper / "figures/sspa_continuous_70.pdf", metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replication", type=Path, default=project / "replication")
    parser.add_argument("--paper", type=Path, default=project / "paper")
    args = parser.parse_args()
    render(args.replication, args.paper)
