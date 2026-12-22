"""Check the paper's nearest-listed rule against interpolated 25-delta risk reversals.

Hold eligible dates and expiries fixed. For this sensitivity only, return to the
unthinned OTM smile and remove the absolute 0.15 log-strike cap. It can exclude
25 delta on high-volatility underlyings. Keep the spread and standardised strike
filters. Require neighbouring strikes around each delta. Never extrapolate.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import scan


def at_delta(slab: pd.DataFrame, side: str) -> float:
    part = slab.loc[slab.optiontype == side].sort_values("strike", ascending=side == "C")
    x = part.abs_delta.to_numpy()
    y = part.mid.to_numpy()
    if not len(x):
        return np.nan
    exact = np.where(x == 0.25)[0]
    if len(exact) == 1:
        return float(y[exact[0]])
    change = np.where((x[:-1] > 0.25) & (x[1:] < 0.25))[0]
    if len(change) != 1:
        return np.nan
    i = change[0]
    return float(y[i] + (0.25 - x[i]) * (y[i + 1] - y[i]) / (x[i + 1] - x[i]))


def interpolated_skews(frame: pd.DataFrame, row) -> list[float]:
    """Interpolate only the smile, so the check also applies without a slope series."""
    mid = (frame.bid_iv + frame.ask_iv) / 2
    money = np.log(frame.strike / frame.forward_price)
    sd = mid * np.sqrt(frame.ttm.clip(lower=0))
    mask = (
        (frame.bid_iv > 0.01)
        & (frame.ask_iv < 2)
        & (frame.bid_iv <= frame.ask_iv)
        & (frame.ask_iv - frame.bid_iv <= 0.03)
        & (frame.bid_price > 0)
        & (frame.ask_price >= frame.bid_price)
        & (frame.discount > 0)
        & (sd > 0)
        & (money.abs() <= 2.25 * sd)
        & (((frame.optiontype == "C") & (money >= 0)) | ((frame.optiontype == "P") & (money < 0)))
    )
    selected = frame.loc[mask].copy()
    selected["mid"] = mid[mask]
    selected["abs_delta"] = np.abs(
        ndtr(-money[mask] / sd[mask] + sd[mask] / 2) - (selected.optiontype == "P").astype(float)
    )
    values = []
    for i in range(1, 5):
        group = selected.loc[np.isclose(selected.ttm * 365, row[f"days{i}"], rtol=0, atol=1e-8)]
        assert group.ttm.nunique() == 1
        values.append(100 * (at_delta(group, "C") - at_delta(group, "P")))
    return values


def precise(frame: pd.DataFrame, row) -> dict:
    values = interpolated_skews(frame, row)
    valid = bool(np.isfinite(values).all())
    sign = scan.skew_class(values) if valid else "unavailable"
    cls = scan.gld.classify(sign, row.low, row.high) if valid else "unavailable"
    return dict(
        symbol=row.symbol,
        date=row.date,
        listed=row["class"],
        listed_skew=row.skew_class,
        interpolated=cls,
        interpolated_skew=sign,
        **{f"skew{i}_pp": v for i, v in enumerate(values, 1)},
    )


def check_symbol(symbol: str) -> pd.DataFrame:
    records = pd.read_csv(scan.OUT / f"{symbol}_3pp.csv", float_precision="round_trip")
    src = scan.source(symbol)
    if src.is_file():
        table = pd.read_parquet(src, columns=scan.COLUMNS)
        by_time = dict(tuple(table.groupby("exchange_time")))
    rows = []
    for _, r in records.loc[records["class"] != "unavailable"].iterrows():
        stamp = pd.Timestamp(r.timestamp)
        if src.is_file():
            q = by_time[stamp]
        else:
            q = pd.read_parquet(
                src / f"{r.date[:7]}.parquet",
                columns=scan.COLUMNS,
                filters=[("exchange_time", "=", stamp)],
            )
        assert q.exchange_time.nunique() == 1
        rows.append(precise(q, r))
    print(symbol, len(rows), flush=True)
    return pd.DataFrame(rows)


def run(symbols: list[str]) -> None:
    dest = scan.OUT / "delta_check"
    dest.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, frame in zip(symbols, pool.map(check_symbol, symbols), strict=True):
            if not frame.empty:
                frame.to_csv(dest / f"{name}.csv", index=False)
    allrows = pd.concat(
        [
            pd.read_csv(p)
            for p in sorted(dest.glob("*.csv"))
            if p.stem in (scan.CACHED | scan.EXTRA)
        ],
        ignore_index=True,
    )
    assert not allrows.duplicated(["symbol", "date"]).any()
    stats = []
    for name, group in allrows.groupby("symbol"):
        valid = group.loc[group.interpolated != "unavailable"]
        stats.append(
            dict(
                symbol=name,
                eligible=len(group),
                bracketed=len(valid),
                positive_listed=(valid.listed == "positive").sum(),
                positive_interp=(valid.interpolated == "positive").sum(),
                negative_listed=(valid.listed == "negative").sum(),
                negative_interp=(valid.interpolated == "negative").sum(),
                joint_changed=(valid.listed != valid.interpolated).sum(),
                skew_changed=(valid.listed_skew != valid.interpolated_skew).sum(),
            )
        )
    result = pd.DataFrame(stats)
    result.to_csv(scan.OUT / "delta_check.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--symbols", nargs="+", choices=list(scan.CACHED | scan.EXTRA))
    arg = cli.parse_args()
    run(
        arg.symbols
        or [s for s in (scan.CACHED | scan.EXTRA) if (scan.OUT / f"{s}_3pp.csv").is_file()]
    )
