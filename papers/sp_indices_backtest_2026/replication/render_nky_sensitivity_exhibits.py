"""Build the manuscript's Nikkei tables and rally figure from the audited candidate files."""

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
from matplotlib.ticker import PercentFormatter

CASES = ("baseline", "substitution_90d", "estimated_6m")
LABELS = ("Frozen baseline", "90-day substitution", "Estimated six-month")
SERIES = {
    "low_60": r"BRC, 60\% continuous",
    "medium_70": r"BRC, 70\% continuous",
    "high_80": r"BRC, 80\% continuous",
    "maturity_70": r"BRC, 70\% maturity-only",
    "accumulator_low": "Accumulator, low",
    "accumulator_medium": "Accumulator, medium",
    "accumulator_high": "Accumulator, high",
    "decumulator_low": "Decumulator, low",
    "decumulator_medium": "Decumulator, medium",
    "decumulator_high": "Decumulator, high",
}


def read_verified(root, manifest, key, name):
    expected = manifest[key][name]
    path = root / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Source checksum differs for {path}")
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def macro(name, rows):
    lines = [" & ".join(row) + r" \\" if isinstance(row, list) else row for row in rows]
    return "\\newcommand{\\" + name + "}{%\n" + "\n".join(lines) + "\n}\n"


def build(rep, out):
    root = rep / "validation_candidates"
    new = root / "20261128/estimated_6m_replay"
    old = root / "20261127/stage5/paired_exhibits"
    exhibits = root / "20261128/stage5/estimated_6m_exhibits"
    replay = json.loads((new / "audit.json").read_text())
    paired = json.loads((old / "manifest.json").read_text())
    est = json.loads((exhibits / "manifest.json").read_text())
    full = (
        read_verified(new, replay, "outputs", "index_comparison.csv")
        .query("window=='full' and composition=='individual'")
        .set_index("series")
    )
    stats = (
        read_verified(new, replay, "outputs", "performance_and_coverage.csv")
        .query("window=='full' and composition=='individual'")
        .groupby("scenario")
    )
    issues = read_verified(new, replay, "outputs", "issuance_comparison.csv").set_index(
        "scenario"
    )
    stress = (
        read_verified(exhibits, est, "outputs", "comparison_performance_stress.csv")
        .query("basis=='zero_carry'")
        .set_index(["series", "window"])
    )
    growth, coverage, windows = [], [], []
    for s, label in SERIES.items():
        if s in ("accumulator_low", "decumulator_low"):
            growth.append(r"\midrule")
        row = full.loc[s]
        growth.append(
            [
                label,
                *[f"{row[c + '_cagr'] * 100:.2f}" for c in CASES],
                *[
                    f"{row['estimated_minus_' + c + '_cagr_bp']:+.1f}"
                    for c in CASES[:2]
                ],
            ]
        )
    for c, label in zip(CASES, LABELS):
        hist = stats.get_group(c)
        assert len(hist) == 10 and hist.missing_navs.sum() == 0
        coverage.append(
            [
                label,
                str(issues.at[c, "brc_issues"]),
                str(issues.at[c, "nky_accrual_quotes_accepted"]),
                f"{hist.reconstructed_navs.sum():,}",
                f"{hist.affected_returns.sum():,}",
            ]
        )
    for s in ("medium_70", "accumulator_medium", "decumulator_medium"):
        windows.append(
            [
                SERIES[s],
                *[
                    f"{stress.loc[(s, w), c + '_total_return'] * 100:.2f}"
                    for w in ("selloff", "rally")
                    for c in CASES
                ],
            ]
        )
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    tables = (
        macro("nikkeiGrowthRows", growth)
        + macro("nikkeiCoverageRows", coverage)
        + macro("nikkeiWindowRows", windows)
    )
    (out / "nikkei_sensitivity_tables.tex").write_bytes(tables.encode("ascii"))

    fig, axes = plt.subplots(1, 2, figsize=(6.15, 2.22))
    fig.subplots_adjust(left=0.083, right=0.99, bottom=0.23, top=0.83, wspace=0.32)
    styles = [("#263e57", "-", 2.4), ("#b56426", "--", 1.5), ("#11736b", "-", 1.6)]
    for c, label, (color, ls, lw) in zip(CASES, LABELS, styles):
        source, manifest = (exhibits, est) if c == "estimated_6m" else (old, paired)
        df = read_verified(source, manifest, "outputs", f"{c}/daily.parquet")
        x = (
            df.query("basis=='zero_carry' and series=='medium_70'")
            .set_index("date")
            .sort_index()
            .loc["2024-01-31":"2025-01-31"]
        )
        ret = x.nav / x.nav.iloc[0] - 1
        assert len(x) == 232
        np.testing.assert_allclose(
            ret.iloc[-1],
            stress.loc[("medium_70", "rally"), c + "_total_return"],
            atol=1e-12,
        )
        axes[0].plot(x.index, ret, color=color, ls=ls, lw=lw, label=label)
        axes[1].step(x.index, x.funded_lines, where="post", color=color, ls=ls, lw=lw)
    for ax, title in zip(axes, ("Cumulative return", "Funded vintages")):
        ax.set_title(title, loc="left", fontsize=9)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=7, length=2)
        ax.grid(axis="y", alpha=0.18)
        ax.set_xlim(x.index[0], x.index[-1])
        ax.set_xticks(pd.to_datetime(["2024-02-01", "2024-07-01", "2025-01-01"]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].set(ylim=(0, 13), yticks=[0, 3, 6, 9, 12])
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=7,
    )
    fig.savefig(
        figures / "nikkei_rally_funding.pdf",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replication", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build(args.replication, args.output or args.replication.parent / "paper")
