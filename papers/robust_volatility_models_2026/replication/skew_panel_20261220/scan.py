"""Construct the monthly four-expiry skew panel using the paper's GLD rule.

Run from the SVM repository root with src on PYTHONPATH. Read only the original
OCA archives and slope files. Use cboe_panel.py for the manuscript table.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from ..calibration_panel_20261217 import dependence as gld
from ..calibration_panel_20261217.design import skew_class, skews
from ..cross_asset_physical_pricing_20261124.oca_inputs import OPTIONS, select
from ..cross_asset_physical_pricing_20261124.panel_inputs import COLUMNS
from .fetch import HISTORY_START

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = OPTIONS / "cache/thetadata_eod_20261211"
OUT = HERE / "results"
REFS = {
    "VIX": "SPX",
    "OVX": "USO",
    "RVX": "RTY",
    "VXN": "NDX",
    "VXD": "INDU",
    "GVZ": "GLD",
    "VXEEM": "EEM",
    "VXEFA": "EFA",
    "VXEWZ": "EWZ",
    "VXTLT": "TLT",
    "VXAPL": "AAPL",
    "VXAZN": "AMZN",
    "BTC DVOL": "BTC",
    "ETH DVOL": "ETH",
}
CACHED = {
    "SPXW": "VIX",
    "USO": "OVX",
    "GLD": "GVZ",
    "EEM": "VXEEM",
    "EWZ": "VXEWZ",
    "TLT": "VXTLT",
    "AAPL": "VXAPL",
    "AMZN": "VXAZN",
    "IWM": "RVX",
    "QQQ": "VXN",
    "BTC": "BTC DVOL",
    "ETH": "ETH DVOL",
}
EXTRA = {
    "EFA": "VXEFA",
    "DIA": "VXD",
    "DJX": "VXD",
    "RUTW": "RVX",
    "NDXP": "VXN",
}
PROXIES = {"IWM", "QQQ", "DIA"}
CRYPTO = {"BTC", "ETH"}
END = pd.Timestamp("2026-10-28")


def beta_path(index: str) -> Path:
    if index.endswith(" DVOL"):
        return ROOT / "dvol_diagnostics_20261030/tables" / f"{index[:3].lower()}_beta_65.csv"
    return ROOT / "empirical_bloomberg_20261029/tables" / f"{index}_panel_beta_65.csv"


def dates(index: str) -> pd.DataFrame:
    """Match the latest available slope without using a future DVOL close."""
    frame = pd.read_csv(
        beta_path(index), parse_dates=["date"], index_col="date", float_precision="round_trip"
    ).rename(columns={"lower": "low", "upper": "high"})
    return month_ends(index, frame)


def month_ends(index: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the last observation of each month, shifting DVOL to its close date."""
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{index}: duplicate or unordered daily dates")
    frame = frame.assign(slope_label=frame.index)
    if index.endswith(" DVOL"):
        # DVOL dates label the start of a daily candle. At 08:00 UTC on d, the
        # last known close belongs to the candle labelled d-1, observed at 00:00.
        frame.index += pd.Timedelta(days=1)
    frame = frame.loc["2016-01-01":END]
    last = frame.groupby(frame.index.to_period("M")).tail(1)
    if not index.endswith(" DVOL"):
        assert len(last) == 130 and last.index[-1] == END
    available = last.dropna(subset=["beta"])
    if not available.beta.between(available.low, available.high).all():
        raise ValueError(f"{index}: invalid slope band")
    return last


def source(symbol: str) -> Path:
    if symbol in EXTRA:
        return HERE / "inputs" / f"{symbol}.parquet"
    if symbol in CRYPTO:
        return OPTIONS / "tardis" / f"{symbol.lower()}_options_oca.parquet"
    if symbol in ("GLD", "QQQ"):
        return DATA / "thetadata_options" / symbol.lower() / "options"
    name = "spxw_400d_bbg" if symbol == "SPXW" else f"{symbol.lower()}_400d"
    return DATA / "thetadata_options_backtest" / name / "options"


def measure(raw: pd.DataFrame, spread: float = 0.03) -> dict:
    """Match GLD's selection and record actual deltas and maturities for diagnostics."""
    money = np.log(raw.strike / raw.forward_price)
    mid = (raw.ask_iv + raw.bid_iv) / 2
    keep = (raw.discount > 0) & (money.abs() <= 2.25 * mid * np.sqrt(raw.ttm.clip(lower=0)))
    chosen = select(raw.loc[keep], spread=spread).copy()
    chosen["mid_iv"] = (chosen.bid_iv + chosen.ask_iv) / 2
    sd = chosen.mid_iv * np.sqrt(chosen.ttm)
    chosen["delta"] = ndtr(-np.log(chosen.strike / chosen.forward_price) / sd + sd / 2) - (
        chosen.optiontype == "P"
    ).astype(float)
    vals = skews(chosen)
    assert len(vals) == 4 and np.isfinite(vals).all()
    row = dict(quotes=len(chosen), skew_class=skew_class(vals))
    gaps = []
    for i, (t, slab) in enumerate(chosen.groupby("ttm"), 1):
        row[f"days{i}"] = t * 365
        row[f"skew{i}_pp"] = vals[i - 1]
        pair = {}
        for side in ("C", "P"):
            group = slab[slab.optiontype == side]
            point = group.iloc[np.argmin(np.abs(np.abs(group.delta.values) - 0.25))]
            pair[side] = point.mid_iv
            row[f"delta{i}_{side}"] = abs(point.delta)
            gaps.append(abs(abs(point.delta) - 0.25))
        assert abs(100 * (pair["C"] - pair["P"]) - vals[i - 1]) < 1e-10
    row["max_delta_error"] = max(gaps)
    return row


def observe(
    symbol: str, index: str, dt: pd.Timestamp, slope: pd.Series, quotes: pd.DataFrame, spread: float
) -> dict:
    row = dict(
        index=index,
        reference=symbol if index == "ATM IV" else REFS[index],
        symbol=symbol,
        date=str(dt.date()),
        slope_label=str(slope.slope_label.date()),
        beta=slope.beta,
        low=slope.low,
        high=slope.high,
        partial_month=dt == END,
        spread_cap=spread,
    )
    row["class"] = "unavailable"
    if pd.isna(slope.beta):
        # An all-missing numeric row may be cast to NaT alongside the date label.
        row.update(beta=None, low=None, high=None)
        return dict(row, slope_class="unavailable", reason="No slope on observation date")
    row["slope_class"] = "positive" if slope.low > 0 else "negative" if slope.high < 0 else "mixed"
    if symbol in EXTRA and dt < pd.Timestamp(HISTORY_START):
        return dict(row, reason="Before ThetaData extraction window")
    if quotes.empty:
        if symbol in EXTRA:
            return dict(row, reason="No OCA slice on date")
        return dict(row, reason="No quote on date")
    if quotes.exchange_time.nunique() != 1:
        return dict(row, reason="Multiple timestamps")
    row["timestamp"] = str(quotes.exchange_time.iloc[0])
    try:
        row.update(measure(quotes, spread))
    except ValueError as exc:
        return dict(row, reason=str(exc))
    row["class"] = gld.classify(row["skew_class"], slope.low, slope.high)
    return row


def observations(
    symbol: str, index: str, monthly: pd.DataFrame, spread: float = 0.03
) -> pd.DataFrame:
    """Match option quotes to an explicit slope calendar, without reading previous results."""
    src = source(symbol)
    if src.is_file():
        frame = pd.read_parquet(src, columns=COLUMNS)
        if symbol in CRYPTO:
            utc = frame.exchange_time.dt.tz_convert("UTC")
            if not (utc == utc.dt.normalize() + pd.Timedelta(hours=8)).all():
                raise ValueError(f"{symbol}: expected Deribit snapshots at 08:00 UTC")
            keys = utc.dt.date
        else:
            keys = frame.exchange_time.dt.tz_convert("America/New_York").dt.date
        by_date = dict(tuple(frame.groupby(keys)))
    elif not src.is_dir():
        raise FileNotFoundError(src)
    rows = []
    for dt, slope in monthly.iterrows():
        if src.is_file():
            q = by_date.get(dt.date(), pd.DataFrame())
        else:
            path = src / f"{dt:%Y-%m}.parquet"
            a = dt.tz_localize("America/New_York")
            b = a + pd.DateOffset(days=1)
            q = pd.read_parquet(
                path,
                columns=COLUMNS,
                filters=[
                    ("exchange_time", ">=", a.tz_convert("UTC")),
                    ("exchange_time", "<", b.tz_convert("UTC")),
                ],
            )
        rows.append(observe(symbol, index, dt, slope, q, spread))
    obs = pd.DataFrame(rows)
    assert obs.date.is_unique
    return obs


def scan_symbol(symbol: str, spread: float = 0.03) -> None:
    index = (CACHED | EXTRA)[symbol]
    obs = observations(symbol, index, dates(index), spread)
    if symbol == "GLD" and spread == 0.03:
        old = pd.read_csv(gld.HERE / "gld_dependence.csv")
        assert old.date.equals(obs.date) and old["class"].equals(obs["class"])
        for col in ["beta", "low", "high", *[f"skew{i}_pp" for i in range(1, 5)]]:
            np.testing.assert_allclose(old[col], obs[col], rtol=0, atol=1e-10, equal_nan=True)
    path = OUT / f"{symbol}_{spread * 100:.0f}pp.csv"
    obs.to_csv(path, index=False, lineterminator="\n")
    print(symbol, obs["class"].value_counts().to_dict(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", choices=list(CACHED | EXTRA), default=list(CACHED))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--spread", type=float, default=0.03)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(scan_symbol, s, args.spread) for s in args.symbols]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
