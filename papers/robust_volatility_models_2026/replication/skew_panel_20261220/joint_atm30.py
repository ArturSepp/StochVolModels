"""Apply the paper's leverage estimator to forward-ATM 30-day IV.

Use the original monthly skew observations unchanged. For the two Cboe
names report both the published-history comparison and a second Cboe fit
on exactly the ATM increment dates. This module is fully offline.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from ..empirical_bloomberg_20261029.run_descriptive import local_beta
from . import atm30 as atm, scan

CBOE = {s: scan.CACHED[s] for s in atm.DIRECT}
SPLITS = {
    "NVDA": {"2021-07-20": 4, "2024-06-10": 10},
    "TSLA": {"2020-08-31": 5, "2022-08-25": 3},
}
SPAN = 65
BAND = ["beta", "low", "high"]


def levels(name):
    return pd.read_csv(
        atm.BBG / "inputs" / f"bloomberg_{name}.csv", index_col="date", parse_dates=True
    )


def underlying(symbol: str, panel: pd.DataFrame):
    """Use the original split-adjusted paper closes, or adjust as-traded OCA prices."""
    if symbol in CBOE:
        return panel[symbol + " US Equity"].dropna().rename("spot")
    p = scan.OPTIONS / "thetadata_archive_20261211" / "underlying" / f"{symbol}.parquet"
    a = pd.read_parquet(p, columns=["date", "price"]).set_index("date").price.sort_index()
    a.index = pd.DatetimeIndex(a.index)
    a = a.loc[: scan.END].astype(float).copy()
    assert a.index.is_unique and a.gt(0).all()
    for ex_date, factor in SPLITS.get(symbol, {}).items():
        t = pd.Timestamp(ex_date)
        assert t in a.index and abs(np.log(a.at[t] / a.shift().at[t] * factor)) < 0.25
        a.loc[a.index < t] /= factor
    assert np.log(a).diff().abs().max() < 0.5
    return a.rename("spot")


def increments(spot: pd.Series, vol: pd.Series) -> pd.DataFrame:
    """Same close-to-close gaps and units as run_expanded_panel.increments."""
    lv = pd.concat([spot.rename("spot"), vol.rename("vol")], axis=1, sort=True).dropna()
    lv = lv.loc[(lv > 0).all(axis=1)].copy()
    assert lv.index.is_unique and lv.index.is_monotonic_increasing
    g = lv.index.to_series().diff().dt.days
    diff = pd.DataFrame(
        dict(start=lv.index.to_series().shift(), x=np.log(lv.spot).diff(), y=lv.vol.diff())
    )
    return diff.loc[g.between(1, 4)].dropna()


def slopes(inc: pd.DataFrame):
    return pd.DataFrame(
        local_beta(inc.x.to_numpy(), inc.y.to_numpy(), SPAN), index=inc.index, columns=BAND
    ).dropna()


def classify(frame, prefix="", skew="skew_class"):
    k = frame[skew]
    lo = frame[prefix + "low"]
    hi = frame[prefix + "high"]
    ok = k.isin(["positive", "mixed", "negative"]) & lo.notna() & hi.notna()
    return pd.Series(
        np.select(
            [~ok, k.eq("positive") & lo.gt(0), k.eq("negative") & hi.lt(0)],
            ["unavailable", "positive", "negative"],
            default="mixed",
        ),
        index=frame.index,
    )


def check_cboe(symbol, prices, vols):
    name = CBOE[symbol]
    c = (vols[name + " Index"] / 100).loc["2000-01-01" : scan.END].dropna()
    reference = pd.read_csv(scan.beta_path(name), index_col="date", parse_dates=True)
    repeat = slopes(increments(prices, c))
    assert repeat.index.equals(reference.index)
    gap = (repeat - reference).abs().to_numpy().max()
    assert gap < 1e-10
    return c, reference, gap


def csv_parts(symbol):
    paths = sorted((atm.PARTS / symbol).glob("*.csv"))
    cal = atm.session_calendar()
    assert [p.stem for p in paths] == list(cal.strftime("%Y-%m").unique()), symbol
    rows = pd.concat(
        [
            pd.read_csv(f, float_precision="round_trip", parse_dates=["date"], index_col="date")
            for f in paths
        ]
    )
    assert rows.index.is_unique and rows.index.isin(cal).all() and rows.symbol.eq(symbol).all()
    assert rows.index.is_monotonic_increasing
    rows = rows.reindex(cal).rename_axis("date")
    rows["symbol"] = symbol
    rows["status"] = np.select(
        [rows.input_sha256.isna(), rows.atm30.isna()],
        ["missing snapshot", "no usable maturity bracket"],
        default="ok",
    )
    # Reconstruct total variance and both log-strike interpolants independently.
    v = rows.dropna(subset=["atm30"])
    assert v.days_near.le(30).all() and v.days_far.ge(30).all()
    assert v.weight_far.between(0, 1).all() and v.atm30.between(0.01, 2).all()
    for label in ("near", "far"):
        z = v.filter(regex="_" + label + "$").rename(columns=lambda c: c.removesuffix("_" + label))
        assert z.strike_lo.le(z.forward).all() and z.strike_hi.ge(z.forward).all()
        distinct = z[z.strike_hi > z.strike_lo]
        weight = np.log(distinct.forward / distinct.strike_lo) / np.log(
            distinct.strike_hi / distinct.strike_lo
        )
        np.testing.assert_allclose(
            distinct.atm,
            distinct.iv_lo + weight * (distinct.iv_hi - distinct.iv_lo),
            rtol=0,
            atol=1e-10,
        )
    np.testing.assert_allclose(
        (1 - v.weight_far) * v.days_near + v.weight_far * v.days_far, 30.0, rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        v.atm30**2 * 30,
        (1 - v.weight_far) * v.atm_near**2 * v.days_near + v.weight_far * v.atm_far**2 * v.days_far,
        rtol=0,
        atol=1e-10,
    )
    return rows.drop(columns=["date_near", "date_far"], errors="ignore")


def fit(symbol, table, prices, vols):
    daily = csv_parts(symbol)
    spot = underlying(symbol, prices)
    daily["spot"] = spot
    assert daily.spot.notna().all()
    inc = increments(spot, daily.atm30)
    estimates = slopes(inc)
    daily = daily.join(
        inc.rename(columns={"x": "log_return", "y": "change_atm30", "start": "increment_start"})
    ).join(estimates)
    daily["atm30_pct"] = daily.atm30 * 100
    stats = dict(
        symbol=symbol,
        first=daily.atm30.first_valid_index().date(),
        last=daily.atm30.last_valid_index().date(),
        sessions=len(daily),
        quotes=daily.atm30.count(),
        missing_snapshot=daily.input_sha256.isna().sum(),
        no_bracket=daily.status.eq("no usable maturity bracket").sum(),
        inverted=daily.inverted_total_variance.eq(True).sum(),
        increments=len(inc),
        estimates=len(estimates),
        beta_pos_daily_pct=100 * estimates.beta.gt(0).mean(),
    )
    if symbol in CBOE:
        c, ref, gap = check_cboe(symbol, spot, vols)
        daily["cboe"] = c
        daily = daily.join(ref.add_prefix("cboe_"))
        # Re-estimate the index using only the observation pairs used by ATM.
        paired = inc.copy()
        paired["y"] = c.reindex(inc.index).to_numpy() - c.reindex(inc.start).to_numpy()
        assert paired.y.notna().all()
        daily["change_cboe"] = paired.y
        daily = daily.join(slopes(paired).add_prefix("paired_"))
        stats["cboe_beta_replay_max_abs"] = gap
    orig = table.loc[table.symbol.eq(symbol)].copy().set_index("date")
    if symbol in CBOE:
        # Check the saved signs using the original index slope and band.
        assert classify(orig).eq(orig["class"]).all()
    orig = orig.rename(columns={**{x: "old_" + x for x in BAND}, "class": "old_class"})
    keep = [
        "symbol",
        "skew_class",
        "interpolated_skew",
        "reason",
        "old_class",
        *[f"skew{i}_pp" for i in range(1, 5)],
    ]
    monthly = orig[keep].join(daily.drop(columns=["symbol"]), how="left")
    monthly["class"] = classify(monthly)
    monthly["interpolated_class"] = classify(monthly, skew="interpolated_skew")
    monthly["status"] = np.select(
        [monthly.skew_class.isna(), monthly.atm30.isna(), monthly.beta.isna()],
        ["no eligible four-expiry skew", "no daily ATM30", "no slope on date"],
        default="ok",
    )
    assert monthly.status.eq("ok").equals(monthly["class"].ne("unavailable"))
    if symbol in CBOE:
        monthly["cboe_class"] = classify(monthly, "cboe_")
        monthly["paired_class"] = classify(monthly, "paired_")
        assert monthly.cboe_class.eq(monthly.old_class).all()
        assert monthly.loc[monthly.status.eq("ok"), "paired_class"].ne("unavailable").all()
    return daily, monthly, stats


def summary(z):
    x = z[z.status.eq("ok")]
    result = dict(
        symbol=z.symbol.iloc[0],
        skew_dates=z.skew_class.notna().sum(),
        no_atm=z.status.eq("no daily ATM30").sum(),
        no_slope=z.status.eq("no slope on date").sum(),
        N=len(x),
        first=x.index.min().date(),
        last=x.index.max().date(),
        beta_pos=x.beta.gt(0).sum(),
        band_pos=x.low.gt(0).sum(),
        band_neg=x.high.lt(0).sum(),
        skew_pos=x.skew_class.eq("positive").sum(),
        skew_neg=x.skew_class.eq("negative").sum(),
        joint_pos=x["class"].eq("positive").sum(),
        joint_neg=x["class"].eq("negative").sum(),
        mixed=x["class"].eq("mixed").sum(),
    )
    assert result["joint_pos"] + result["mixed"] + result["joint_neg"] == len(x)
    for key in ("beta_pos", "skew_pos", "skew_neg", "joint_pos", "joint_neg"):
        result[key + "_pct"] = 100 * result[key] / len(x)
    matched = x[x.interpolated_class.ne("unavailable")]
    result.update(
        interp_N=len(matched),
        listed_pos_paired=matched["class"].eq("positive").sum(),
        interp_pos=matched.interpolated_class.eq("positive").sum(),
        listed_neg_paired=matched["class"].eq("negative").sum(),
        interp_neg=matched.interpolated_class.eq("negative").sum(),
        interp_changed=matched["class"].ne(matched.interpolated_class).sum(),
    )
    return result


def comparison(daily, z):
    s = z.symbol.iloc[0]
    d = daily.dropna(subset=["atm30", "cboe"])
    x = z[z.status.eq("ok")]
    gap = (d.atm30 - d.cboe) * 100
    rec = dict(
        symbol=s,
        index=CBOE[s],
        daily_N=len(d),
        mean_atm_pp=100 * d.atm30.mean(),
        mean_cboe_pp=100 * d.cboe.mean(),
        mean_gap_pp=gap.mean(),
        rmse_gap_pp=np.sqrt(np.mean(gap**2)),
        level_corr=d.atm30.corr(d.cboe),
        change_corr=d.change_atm30.corr(d.change_cboe),
        increment_N=d.change_atm30.count(),
        monthly_N=len(x),
    )
    for prefix, cl in [("", "class"), ("cboe_", "cboe_class"), ("paired_", "paired_class")]:
        key = prefix or "atm_"
        rec[key + "beta_pos"] = x[prefix + "beta"].gt(0).sum()
        rec[key + "joint_pos"] = x[cl].eq("positive").sum()
        rec[key + "joint_neg"] = x[cl].eq("negative").sum()
        if prefix:
            rec[key + "beta_corr"] = x.beta.corr(x[prefix + "beta"])
            rec[key + "beta_sign_agree"] = x.beta.gt(0).eq(x[prefix + "beta"].gt(0)).sum()
            rec[key + "agree"] = x["class"].eq(x[cl]).sum()
    return rec


def run(symbols, dest: Path):
    dest.mkdir(exist_ok=True, parents=True)
    vols = levels("volatility")
    prices = levels("reference_split_adjusted")
    table = pd.read_csv(
        scan.OUT / "oca_history/stock_months.csv",
        parse_dates=["date"],
        float_precision="round_trip",
    )
    summaries, comparisons, coverage, monthly, daily = [], [], [], [], []
    for s in symbols:
        d, m, info = fit(s, table, prices, vols)
        daily.append(d)
        monthly.append(m)
        coverage.append(info)
        summaries.append(summary(m))
        if s in CBOE:
            comparisons.append(comparison(d, m))
    byday = pd.concat(daily)
    byday.to_csv(dest / "daily_detail.csv")
    byday.reset_index().pivot(index="date", columns="symbol", values="atm30_pct")[
        list(symbols)
    ].to_csv(dest / "atm30_vol_points.csv")
    pd.DataFrame(coverage).to_csv(dest / "coverage.csv", index=False)
    mon = pd.concat(monthly)
    mon.to_csv(dest / "monthly_detail.csv")
    active = mon[mon.status.eq("ok")]
    active[active["class"].eq("positive")].to_csv(dest / "joint_positive_dates.csv")
    clean = active[active.symbol.isin(CBOE)]
    clean[clean["class"].ne(clean.cboe_class)].to_csv(dest / "changed_classifications.csv")
    common = active.reset_index().pivot(index="date", columns="symbol", values="class").dropna()
    common.to_csv(dest / "common_dates.csv")
    pd.DataFrame([summary(m[m.index.isin(common.index)]) for m in monthly]).to_csv(
        dest / "common_summary.csv", index=False
    )
    pd.DataFrame(comparisons).to_csv(dest / "cboe_comparison.csv", index=False)
    result = pd.DataFrame(summaries)
    result.to_csv(dest / "joint_summary.csv", index=False)
    print(
        result[
            [
                "symbol",
                "skew_dates",
                "N",
                "beta_pos",
                "band_pos",
                "skew_pos",
                "joint_pos",
                "joint_neg",
                "mixed",
                "interp_pos",
            ]
        ].to_string(index=False)
    )
    print("Common dates", len(common))
    print(
        pd.DataFrame(comparisons)[
            [
                "symbol",
                "monthly_N",
                "level_corr",
                "change_corr",
                "atm_joint_neg",
                "cboe_joint_neg",
                "cboe_agree",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive-only", action="store_true")
    if cli.parse_args().archive_only:
        run(atm.SYMS, atm.OUT / "archive_check")
    else:
        run(atm.SYMS, atm.OUT)
