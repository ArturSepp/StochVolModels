"""Attribute published NAV gaps and reconcile the independent stress-window revaluation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WINDOWS = {"selloff": ("2020-01-31", "2020-03-31"), "rally": ("2024-01-31", "2025-01-31")}


def term_slice_check(cache, output):
    source = cache / "market.csv"
    digest = json.loads((HERE / "svm_results/run_manifest.json").read_text())["market_sha256"]
    if sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError("Market file differs from the published archive")
    raw = pd.read_csv(source, index_col="date")
    calibration = pd.read_csv(HERE / "svm_results/coverage.csv").set_index("day")
    rows = []
    for window, (start, end) in WINDOWS.items():
        dates = calibration.loc[start:end].index
        for name in ("SPX", "SX5E", "NKY"):
            iv = np.stack(
                [
                    raw.loc[dates, [f"{name}_{t}_{k}" for k in (80, 90, 100, 110, 120)]].to_numpy()
                    for t in (90, 180, 360)
                ]
            )
            complete = np.isfinite(iv).all(axis=(0, 2))
            rows.append(
                dict(
                    window=window,
                    name=name,
                    scheduled=len(dates),
                    all_three_raw=complete.sum(),
                    identical_five_strikes=np.all(
                        iv[:, complete, :] == iv[1, complete, :], axis=(0, 2)
                    ).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(output / "term_slice_check.csv", index=False)


def published_gaps():
    brc = pd.read_csv(HERE / "svm_results/coverage.csv").set_index("day")
    rejected = pd.read_csv(HERE / "svm_results/failed_fits.csv")
    rejected["reason"] = rejected.status.where(
        ~rejected.diagnostic.str.startswith("input call arbitrage"), "call_arbitrage"
    )
    reasons = rejected.set_index(["day", "name"]).reason.to_dict()
    books = pd.read_csv(HERE / "svm_results/daily_attribution.csv")
    rows = []
    for leg in books[books.nav.isna()].itertuples():
        market = brc.loc[leg.day]
        detail = [
            name + "/" + reasons[leg.day, name]
            for name in ("SPX", "SX5E", "NKY")
            if (leg.day, name) in reasons
        ]
        if "dependence_tolerance_exceeded" in leg.status:
            detail.append("basket/bridge_width")
        rows.append(
            (leg.day, leg.label, market[leg.label + "_uncertified_live_notes"], "|".join(detail))
        )
    names = pd.read_csv(
        HERE / "accumulator_results/by_name.csv",
        usecols=["date", "name", "side", "tier", "composition", "unpriced_legs", "nav"],
    )
    missing = names[names.composition.eq("individual") & names.nav.isna()].copy()
    missing["detail"] = [
        n + "/" + reasons.get((d, n), "contract_mark") for d, n in zip(missing.date, missing.name)
    ]
    for (d, side, tier), g in missing.groupby(["date", "side", "tier"]):
        rows.append((d, f"{side}_{tier}", g.unpriced_legs.sum(), "|".join(sorted(g.detail))))
    gaps = pd.DataFrame(rows, columns=["date", "series", "unpriced_legs", "drivers"])
    if gaps.duplicated(["date", "series"]).any() or gaps.drivers.eq("").any():
        raise ValueError("Unattributed or duplicate NAV gap")
    return gaps.sort_values(["date", "series"])


def compare(output, gaps):
    published = []
    for fname, datecol in [
        ("svm_results/daily_indices.csv", "day"),
        ("accumulator_results/indices.csv", "date"),
    ]:
        x = pd.read_csv(HERE / fname).set_index(datecol).filter(regex="_nav$")
        x.columns = x.columns.str.removesuffix("_nav")
        published.append(x)
    raw = pd.concat(published, axis=1, join="inner").rename_axis("date")
    raw = raw.melt(ignore_index=False, var_name="series", value_name="original").reset_index()
    keys = ["date", "series"]
    missing = raw[raw.original.isna()].set_index(keys).sort_index()
    if not missing.index.equals(gaps.set_index(keys).sort_index().index):
        raise ValueError("Attribution disagrees with the published index calendars")
    levels = output / "daily_three_anchors_levels.csv"
    if not levels.exists():
        return
    recovered = pd.read_csv(levels)
    fits = pd.read_csv(output / "daily_three_anchors_fits.csv").set_index(["date", "name"]).method
    returns = pd.read_csv(output / "endpoints_three_anchors_returns.csv").set_index(
        ["window", "series"]
    )
    sensitivity = pd.read_csv(output / "endpoints_flat_atm_returns.csv").set_index(
        ["window", "series"]
    )
    rows, summaries = [], []
    for window, (start, end) in WINDOWS.items():
        official = raw[raw.date.between(start, end)]
        test = recovered[recovered.date.between(start, end)]
        g = official.merge(test, on=keys, how="outer", indicator=True, validate="1:1")
        if not g._merge.eq("both").all() or g.nav.isna().any():
            raise ValueError("Missing joint session or residual NAV gap")
        np.testing.assert_allclose(g.original, g.published_nav, equal_nan=True)
        available = g.original.notna()
        np.testing.assert_allclose(
            g.loc[available, "nav"], g.loc[available, "original"], atol=1e-10, rtol=1e-11
        )
        g = g.merge(gaps, on=keys, how="left", validate="1:1").sort_values(keys)
        g["window"] = window
        g["daily_return"] = g.groupby("series").nav.pct_change(fill_method=None)
        g["published_daily_return"] = g.groupby("series").original.pct_change(fill_method=None)
        g["return_uses_recovery"] = (
            (g.daily_return.notna() & g.published_daily_return.isna())
            .astype("boolean")
            .where(g.daily_return.notna())
        )
        basis = []
        for row in g.itertuples():
            methods = []
            for driver in row.drivers.split("|") if pd.notna(row.drivers) else ():
                name, reason = driver.split("/")
                method = "refined_bridge" if reason == "bridge_width" else fits.at[(row.date, name)]
                methods.append(f"{name}/{method}")
            basis.append("|".join(methods) or "published")
        g["valuation_basis"] = basis
        paired = g.published_daily_return.notna()
        np.testing.assert_allclose(
            g.loc[paired, "daily_return"], g.loc[paired, "published_daily_return"], atol=1e-12
        )
        rows.append(
            g[
                [
                    "window",
                    "date",
                    "series",
                    "nav",
                    "daily_return",
                    "original",
                    "published_daily_return",
                    "valuation_basis",
                    "return_uses_recovery",
                    "drivers",
                ]
            ]
        )
        for series, part in g.groupby("series"):
            ret = np.expm1(np.log1p(part.daily_return.dropna()).sum())
            ref = returns.loc[(window, series), "endpoint_return"]
            np.testing.assert_allclose(ret, ref, atol=1e-12)
            x = part.set_index("date").nav
            dd = x / x.cummax() - 1
            orig = part.set_index("date").original.dropna()
            summaries.append(
                dict(
                    window=window,
                    series=series,
                    published_closes=len(orig),
                    recovered_closes=len(x) - len(orig),
                    daily_returns=part.daily_return.count(),
                    window_return=ret,
                    flat_atm_endpoint_return=sensitivity.loc[(window, series), "endpoint_return"],
                    observed_drawdown=(orig / orig.cummax() - 1).min(),
                    recovered_drawdown=dd.min(),
                    trough=dd.idxmin(),
                )
            )
    daily = pd.concat(rows)
    daily.to_csv(output / "stress_daily.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "stress_summary.csv", index=False)
    plot_paths(daily, output)


def plot_paths(daily, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    series = {
        "medium_70": "BRC, 70% continuous",
        "accumulator_medium": "Medium accumulator",
        "decumulator_medium": "Medium decumulator",
    }
    fig, axes = plt.subplots(3, 2, figsize=(10.4, 7.8), sharex="col")
    for i, (key, label) in enumerate(series.items()):
        for j, window in enumerate(WINDOWS):
            ax = axes[i, j]
            a = daily[(daily.series == key) & (daily.window == window)].sort_values("date")
            dates = pd.to_datetime(a.date)
            norm = 100 / a.nav.iloc[0]
            (line,) = ax.plot(dates, norm * a.nav, color="#b65b30", lw=1.5, label="Completed path")
            valid = a.original.notna()
            dots = ax.scatter(
                dates[valid],
                norm * a.loc[valid, "original"],
                color="#173956",
                s=10,
                zorder=3,
                label="Published close",
            )
            ax.axhline(100, color="#989898", lw=0.65, ls="--", zorder=0)
            ax.grid(axis="y", color="#dddddd", lw=0.55)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(label if j == 0 else "", loc="left", fontsize=10)
            ax.tick_params(labelsize=8)
            locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    for j, title in enumerate(("31 Jan – 31 Mar 2020", "31 Jan 2024 – 31 Jan 2025")):
        fig.text(0.085 + j * 0.49, 0.965, title, va="top", fontsize=12, fontweight="bold")
    fig.supylabel("Gross USD NAV, opening close = 100", fontsize=10, x=0.013)
    fig.legend(
        [line, dots],
        ["Completed path", "Published close"],
        loc="lower center",
        frameon=False,
        ncol=2,
    )
    fig.subplots_adjust(top=0.90, bottom=0.11, left=0.085, right=0.98, hspace=0.36, wspace=0.18)
    fig.savefig(output / "stress_mark_coverage.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "diagnostics/stress_marks")
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    if args.cache:
        term_slice_check(args.cache, dest)
    data = published_gaps()
    compare(dest, data)
    data.to_csv(dest / "gap_drivers.csv", index=False)
