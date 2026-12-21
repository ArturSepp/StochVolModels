"""Publish the recovered daily indices, provenance, performance and benchmark comparison."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_stress_coverage import WINDOWS, published_gaps
from recovered_history_figures import plot_benchmark, plot_history
from svm_brc_reports import benchmark_intervals, tracking
from verify_recovered_books import reconcile

HERE = Path(__file__).resolve().parent


def daily_history(output):
    frames = []
    for path, date_col, return_suffix in [
        ("svm_results/daily_indices.csv", "day", "_daily_return"),
        ("accumulator_results/indices.csv", "date", "_return"),
    ]:
        src = pd.read_csv(HERE / path).set_index(date_col)
        if not src.index.is_unique or not src.index.is_monotonic_increasing:
            raise ValueError(f"Invalid market calendar in {path}")
        for col in src.filter(regex="_nav$"):
            series = col.removesuffix("_nav")
            frames.append(
                pd.DataFrame(
                    dict(
                        date=src.index,
                        series=series,
                        published_nav=src[col],
                        published_daily_return=src[series + return_suffix],
                    )
                ).reset_index(drop=True)
            )
    data = pd.concat(frames, ignore_index=True).sort_values(["series", "date"])
    if data.groupby("date").series.nunique().ne(10).any():
        raise ValueError("Incomplete source panel")
    gaps = published_gaps()
    levels = pd.read_csv(output / "recovery_levels.csv").rename(
        columns={"published_nav": "reference_nav"}
    )
    merged = data.merge(levels, on=["date", "series"], how="left", validate="1:1", indicator=True)
    overlap = merged._merge.eq("both")
    if len(levels) != overlap.sum():
        raise ValueError("Recovered date or series outside published panel")
    np.testing.assert_allclose(
        merged.loc[overlap, "reference_nav"], merged.loc[overlap, "published_nav"], equal_nan=True
    )
    comparable = overlap & merged.published_nav.notna()
    np.testing.assert_allclose(
        merged.loc[comparable, "nav"],
        merged.loc[comparable, "published_nav"],
        rtol=1e-11,
        atol=1e-10,
    )
    data = merged.drop(columns=["reference_nav", "_merge"]).merge(
        gaps, on=["date", "series"], how="left", validate="1:1"
    )
    data["nav_reconstructed"] = data.published_nav.isna()
    if not data.nav_reconstructed.equals(data.drivers.notna()):
        raise ValueError("Gap attribution disagrees with source NAVs")
    data["nav"] = data.published_nav.fillna(data.nav)
    if not (np.isfinite(data.nav) & data.nav.gt(0)).all():
        raise ValueError("Incomplete or nonpositive NAV")
    data = data.sort_values(["series", "date"])
    data["daily_return"] = data.groupby("series").nav.pct_change(fill_method=None)
    data["return_uses_recovery"] = (
        (data.nav_reconstructed | data.groupby("series").nav_reconstructed.shift(fill_value=False))
        .astype("boolean")
        .where(data.daily_return.notna())
    )
    present = data.published_daily_return.notna()
    if not present.equals(data.return_uses_recovery.eq(False).fillna(False).astype(bool)):
        raise ValueError("Flag does not reconcile with both original endpoints")
    np.testing.assert_allclose(
        data.loc[present, "daily_return"], data.loc[present, "published_daily_return"], atol=1e-12
    )
    fits = pd.read_csv(output / "recovery_fits.csv").set_index(["date", "name"])
    if not fits.index.is_unique:
        raise ValueError("Duplicate recovered marginal")
    if not fits.refined_error_iv_bp.between(0.0, 5.0).all():
        raise ValueError("Uncertified replacement marginal in recovery archive")
    basis = []
    for row in data.itertuples():
        methods = []
        for driver in row.drivers.split("|") if pd.notna(row.drivers) else ():
            name, reason = driver.split("/")
            if reason == "bridge_width":
                method = "refined_bridge"
            elif reason == "contract_mark":
                method = "refined_pde"
            else:
                method = fits.at[(row.date, name), "method"]
            methods.append(f"{name}/{method}")
        basis.append("|".join(methods) or "published")
    data["valuation_basis"] = basis
    data["unpriced_legs"] = data.unpriced_legs.fillna(0).astype(int)
    return data[
        [
            "date",
            "series",
            "nav",
            "daily_return",
            "nav_reconstructed",
            "return_uses_recovery",
            "valuation_basis",
            "published_nav",
            "published_daily_return",
            "drivers",
            "unpriced_legs",
        ]
    ].sort_values(["date", "series"])


def performance(daily):
    rows = []
    spans = {"history": (daily.date.min(), daily.date.max()), **WINDOWS}
    for window, (start, end) in spans.items():
        group = daily[daily.date.between(start, end)]
        years = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
        for series, g in group.groupby("series"):
            x = g.set_index("date").nav
            dd = x / x.cummax() - 1
            ret = x.iloc[-1] / x.iloc[0] - 1
            r = g.daily_return.iloc[1:]
            if len(r) != r.count() or x.index[0] != start or x.index[-1] != end:
                raise ValueError(f"Incomplete {window} for {series}")
            np.testing.assert_allclose(np.expm1(np.log1p(r).sum()), ret, atol=1e-12)
            trough = dd.idxmin()
            rows.append(
                dict(
                    window=window,
                    series=series,
                    start=start,
                    end=end,
                    sessions=len(x),
                    daily_returns=len(r),
                    reconstructed_navs=int(g.nav_reconstructed.sum()),
                    flagged_returns=int(g.return_uses_recovery.iloc[1:].sum()),
                    start_nav=x.iloc[0],
                    end_nav=x.iloc[-1],
                    total_return=ret,
                    cagr=(1 + ret) ** (1 / years) - 1,
                    annual_vol=r.std(ddof=1) * np.sqrt(252),
                    worst_drawdown=dd.min(),
                    peak=x.loc[:trough].idxmax(),
                    trough=trough,
                )
            )
    stats = pd.DataFrame(rows)
    prior = (
        pd.read_csv(HERE / "diagnostics/stress_marks/stress_summary.csv")
        .set_index(["window", "series"])
        .sort_index()
    )
    current = stats[stats.window != "history"].set_index(["window", "series"]).sort_index()
    if not prior.index.equals(current.index):
        raise ValueError("Stress series mismatch")
    for col, ref in [
        ("total_return", "window_return"),
        ("worst_drawdown", "recovered_drawdown"),
        ("reconstructed_navs", "recovered_closes"),
    ]:
        np.testing.assert_allclose(current[col], prior[ref], atol=1e-12)
    archived = pd.read_csv(HERE / "diagnostics/stress_marks/stress_daily.csv")
    both = archived.merge(
        daily, on=["date", "series"], validate="1:1", suffixes=("_stress", "_history")
    )
    if len(both) != len(archived) or not both.original.isna().equals(both.nav_reconstructed):
        raise ValueError("Stress-window availability differs from prior audit")
    np.testing.assert_allclose(both.nav_stress, both.nav_history, rtol=1e-11, atol=1e-10)
    return stats


def benchmark(daily):
    old = pd.read_csv(HERE / "svm_results/sspa_matched.csv", parse_dates=["day", "previous_day"])
    panel = (
        pd.read_csv(HERE / "svm_results/daily_attribution.csv", parse_dates=["day"])
        .query("label=='maturity_70'")
        .set_index("day")
    )
    proxy = daily[daily.series.eq("maturity_70")].copy()
    proxy.index = pd.to_datetime(proxy.date)
    panel["nav"] = proxy.nav
    benchmark_levels = old.set_index("day").published_level.copy()
    first = old.iloc[0]
    benchmark_levels.loc[first.previous_day] = first.published_level / (1 + first.sspa_return)
    levels = benchmark_levels.sort_index()
    matched = benchmark_intervals(panel, levels, start=levels.index[0])
    np.testing.assert_array_equal(matched.day, old.day)
    np.testing.assert_allclose(matched.sspa_return, old.sspa_return, atol=1e-12)
    valid = old.proxy_net_return.notna()
    np.testing.assert_allclose(
        matched.loc[valid, "proxy_net_return"], old.loc[valid, "proxy_net_return"], atol=1e-12
    )
    matched["uses_recovery"] = [
        bool(proxy.loc[a:b].nav_reconstructed.any())
        for a, b in zip(matched.previous_day, matched.day)
    ]
    np.testing.assert_array_equal(matched.uses_recovery, ~old.priced)
    summary = tracking(matched)
    one_day = matched[matched.joint_days.eq(1)]
    np.testing.assert_allclose(
        summary["tracking_error_including_uninvested_cash"],
        np.std(one_day.proxy_net_return - one_day.sspa_return, ddof=1) * np.sqrt(252),
        atol=1e-12,
    )
    nav = panel.loc[levels.index, "nav"]
    summary.update(
        first=str(levels.index[0].date()),
        last=str(levels.index[-1].date()),
        gross_return=nav.iloc[-1] / nav.iloc[0] - 1,
        benchmark_return=levels.iloc[-1] / levels.iloc[0] - 1,
        flagged_single_sessions=int((matched.uses_recovery & matched.joint_days.eq(1)).sum()),
    )
    chart = pd.DataFrame(
        dict(
            proxy=nav,
            benchmark=levels,
            cash_weight=panel.cash.reindex(levels.index) / nav,
            nav_reconstructed=proxy.nav_reconstructed.reindex(levels.index),
        )
    )
    cols = [
        "day",
        "previous_day",
        "joint_days",
        "funded_lines",
        "gross_proxy_level",
        "published_level",
        "proxy_gross_return",
        "proxy_net_return",
        "sspa_return",
        "active_return",
        "twelve_lines",
        "uses_recovery",
    ]
    return matched[cols], chart, summary


def publish(output):
    daily = daily_history(output)
    book_check = reconcile(daily, output / "recovery_marks.csv")
    stats = performance(daily)
    matched, chart, metrics = benchmark(daily)
    daily.to_csv(output / "daily_indices.csv", index=False)
    stats.to_csv(output / "performance.csv", index=False)
    matched.to_csv(output / "sspa_intervals.csv", index=False)
    chart.to_csv(output / "sspa_levels.csv", index_label="date")
    plot_history(daily, output, brc=True)
    plot_history(daily, output, brc=False)
    plot_benchmark(chart, output)
    files = [
        "daily_indices.csv",
        "performance.csv",
        "sspa_intervals.csv",
        "sspa_levels.csv",
        "recovery_marks.csv",
        "recovery_fits.csv",
        "recovery_levels.csv",
        "proxy_history.png",
        "accumulator_indices.png",
        "sspa_levels.png",
    ]
    refs = [
        "run_recovered_history.py",
        "audit_stress_marks.py",
        "recovered_history_report.py",
        "verify_recovered_books.py",
        "recovered_history_figures.py",
        "diagnostics/stress_marks/daily_three_anchors_levels.csv",
        "diagnostics/stress_marks/daily_three_anchors_marks.csv",
        "diagnostics/stress_marks/daily_three_anchors_fits.csv",
        "svm_results/run_manifest.json",
        "accumulator_results/run_manifest.json",
        "svm_results/daily_indices.csv",
        "svm_results/issuance_coupons.csv",
        "svm_results/sspa_matched.csv",
        "accumulator_results/indices.csv",
    ]

    def digest(path):
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    manifest = dict(
        start=daily.date.min(),
        end=daily.date.max(),
        sessions=daily.date.nunique(),
        reconstructed_navs=int(daily.nav_reconstructed.sum()),
        flagged_returns=int(daily.return_uses_recovery.sum()),
        benchmark={k: None if pd.isna(v) else v for k, v in metrics.items()},
        independent_cash_check=book_check,
        marking_policy="original issued holdings, strict published NAV preferred; "
        "reprice missing funded positions using same-date certified inputs",
        smile_candidates=["three_anchors", "flat_atm", "two_wings", "flat_wing_mean"],
        mc_paths=4096,
        mc_seed=481,
        bridge_dependence_bound_bp=1.0,
        accrual_pv_tolerance_bp=0.25,
        inputs={f: digest(HERE / f) for f in refs},
        outputs={f: digest(output / f) for f in files},
    )
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"{len(daily):,} NAVs, {daily.daily_return.count():,} returns, "
        f"{manifest['reconstructed_navs']:,} recovered NAVs."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "recovered_history")
    publish(parser.parse_args().output)
