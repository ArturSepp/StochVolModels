"""Build daily constant 30-day forward-ATM quotes from saved OCA option chains.

All inputs/outputs are local. No download or authentication is done here.
"""

from __future__ import annotations

from enum import Enum
import sys
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import scan

DIRECT = ("AAPL", "AMZN")
EXTRA = ("AMD", "META", "MSFT", "NVDA", "TSLA")
SYMS = DIRECT + EXTRA
OUT = scan.OUT / "atm30"
PARTS = scan.HERE / "inputs/atm30/daily"
BBG = scan.ROOT / "empirical_bloomberg_20261029"
TZ = "America/New_York"
FIELDS = (
    "exchange_time ttm strike forward_price discount bid_price ask_price bid_iv ask_iv optiontype"
).split()
# A daily quote needs local strikes around the forward and two liquid expiries.
TARGET = 30.0
LOW = 7.0
HIGH = 60.0


def session_date(series):
    return pd.to_datetime(series, utc=True).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()


def session_calendar():
    spot = pd.read_csv(
        BBG / "inputs/bloomberg_reference_split_adjusted.csv", index_col="date", parse_dates=True
    )
    return spot["SPX Index"].dropna().loc["2016-01-01" : scan.END].index


def forward_atm(q: pd.DataFrame) -> pd.DataFrame:
    """Linear interpolation of OTM mid IV at zero log-forward moneyness.

    Use the nearest valid put below F and call above F. An exact ATM
    strike can supply a midpoint directly. There is no strike extrapolation.
    """
    iv = (q.bid_iv + q.ask_iv) / 2
    k = np.log(q.strike / q.forward_price)
    days = 365 * q.ttm
    ok = (
        days.between(LOW, HIGH)
        & q.discount.gt(0)
        & q.bid_price.gt(0)
        & q.ask_price.ge(q.bid_price)
        & q.bid_iv.gt(0.01)
        & q.ask_iv.lt(2.0)
        & (q.ask_iv - q.bid_iv).between(0, 0.03)
        & k.abs().le(0.15)
        & k.abs().le(iv * np.sqrt(q.ttm.clip(lower=0)))
        & ((q.optiontype.eq("C") & k.ge(0)) | (q.optiontype.eq("P") & k.le(0)))
    )
    a = pd.DataFrame(
        dict(
            timestamp=q.exchange_time[ok],
            days=days[ok],
            k=k[ok],
            iv=iv[ok],
            strike=q.strike[ok],
            f=q.forward_price[ok],
            side=q.optiontype[ok],
        )
    )
    keys = ["timestamp", "days"]
    if a.empty:
        return pd.DataFrame()
    assert a.groupby(keys).f.nunique().max() == 1
    a = a.sort_values("k")
    left = a[a.k <= 0].drop_duplicates(keys, keep="last")
    right = a[a.k >= 0].drop_duplicates(keys, keep="first")
    z = left.merge(right, on=keys, how="inner", suffixes=("_lo", "_hi"), validate="1:1")
    width = z.k_hi - z.k_lo
    w = (-z.k_lo / width.where(width > 0)).fillna(0.5)
    assert w.between(0, 1).all()
    z["atm"] = (1 - w) * z.iv_lo + w * z.iv_hi
    z["max_abs_k"] = np.maximum(-z.k_lo, z.k_hi)
    z["forward"] = z.f_lo
    return z[
        [
            "timestamp",
            "days",
            "atm",
            "strike_lo",
            "strike_hi",
            "forward",
            "iv_lo",
            "iv_hi",
            "max_abs_k",
        ]
    ]


def constant_maturity(slices: pd.DataFrame) -> pd.DataFrame:
    """Interpolate total variance in time. T in days cancels between numerator and denominator."""
    if slices.empty:
        return pd.DataFrame()
    s = slices.sort_values("days")
    left = s.loc[s.days.le(TARGET)].drop_duplicates("timestamp", keep="last")
    right = s.loc[s.days.ge(TARGET)].drop_duplicates("timestamp", keep="first")
    z = left.merge(right, on="timestamp", how="inner", suffixes=("_near", "_far"), validate="1:1")
    width = z.days_far - z.days_near
    w = ((TARGET - z.days_near) / width.where(width > 0)).fillna(0.0)
    assert w.between(0, 1).all()
    n = z.days_near * z.atm_near**2
    f = z.days_far * z.atm_far**2
    z["weight_far"] = w
    z["atm30"] = np.sqrt(((1 - w) * n + w * f) / TARGET)
    z["inverted_total_variance"] = f < n - 1e-12
    z["date"] = session_date(z.timestamp)
    assert z.date.is_unique and z.atm30.gt(0).all()
    return z.sort_values("date")


def process(symbol: str, path: Path) -> None:
    folder = PARTS / symbol
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / (path.stem + ".csv")
    if dst.exists():
        return
    assert symbol in SYMS
    q = pd.read_parquet(path, columns=FIELDS)
    dates = session_date(q.exchange_time).unique()
    rows = pd.DataFrame(dict(date=sorted(dates)))
    assert rows.date.dt.strftime("%Y-%m").eq(path.stem).all()
    rows = rows.loc[rows.date <= scan.END].copy()
    z = forward_atm(q)
    if not z.empty:
        z["date"] = session_date(z.timestamp)
        counts = z.groupby("date").size()
        rows["atm_expiries"] = rows.date.map(counts).fillna(0).astype(int)
        cm = constant_maturity(z)
        rows = rows.merge(cm, on="date", how="left", validate="1:1")
    else:
        rows["atm_expiries"] = 0
        rows["atm30"] = np.nan
    rows["symbol"] = symbol
    rows["paired_reports"] = False
    rows["strike_range"] = 0
    rows["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    tmp = dst.with_suffix(".tmp")
    rows.to_csv(tmp, index=False)
    tmp.replace(dst)


def archived(symbol):
    paths = sorted(
        p for p in scan.source(symbol).glob("*.parquet") if "2016-01" <= p.stem <= "2026-10"
    )
    assert len(paths) == 130
    for path in paths:
        process(symbol, path)
    print("Archive complete", symbol, flush=True)


def _check_options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", action="store_true", help="Read the seven archived stock chains (default)."
    )
    parser.parse_args()


class Locals(Enum):
    ARCHIVE = 1


def run_local(local: Locals):
    if local is not Locals.ARCHIVE:
        raise ValueError(local)
    if __name__ == '__main__' and len(sys.argv) > 1:
        _check_options()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(archived, SYMS))


if __name__ == '__main__':
    run_local(local=Locals.ARCHIVE)
