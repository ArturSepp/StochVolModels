"""Recompute the Cboe, DVOL and stock month-ends from local normalised option chains."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from . import atm30, joint_atm30 as joint, scan


def _stock_volatility(symbol: str, calendar: pd.DatetimeIndex) -> pd.Series:
    """Recompute daily ATM IV without using cached interpolation results or extrapolation."""
    folder = scan.source(symbol)
    parts = []
    for month in calendar.to_period("M").unique():
        quotes = pd.read_parquet(folder / f"{month}.parquet", columns=atm30.FIELDS)
        strikes = atm30.forward_atm(quotes)
        if strikes.empty:
            continue
        daily = atm30.constant_maturity(strikes)
        parts.append(daily.set_index("date").atm30)
    if not parts:
        raise ValueError(f"{symbol}: no usable ATM option chains")
    return pd.concat(parts, verify_integrity=True).reindex(calendar)


def _dvol(symbol: str) -> pd.DataFrame:
    """Fit DVOL on daily returns at midnight UTC. The source labels the candle start."""
    path = scan.ROOT / "dvol_diagnostics_20261030" / "inputs"
    daily = pd.read_csv(
        path / f"{symbol.lower()}_aligned_daily.csv", parse_dates=["date"], index_col="date"
    )
    close = pd.to_datetime(daily.close_timestamp_utc, utc=True)
    expected = daily.index.tz_localize("UTC") + pd.Timedelta(days=1)
    gaps = daily.index.to_series().diff().dropna()
    if not close.eq(expected).all() or not gaps.eq(pd.Timedelta(days=1)).all():
        raise ValueError(f"{symbol}: inconsistent DVOL close dates")
    inc = joint.increments(daily.index_close_usd, daily.dvol_close_points / 100)
    return joint.slopes(inc.loc[(inc.index - inc.start) == pd.Timedelta(days=1)])


def rebuild(output: Path, series: tuple[tuple[str, str, str, str], ...], workers: int = 3) -> None:
    """Write the two monthly inputs using only the paper's direct option roots."""
    prices = joint.levels("reference_split_adjusted")
    vols = joint.levels("volatility").loc["2000-01-01" : scan.END]
    calendar = prices["SPX Index"].dropna().loc["2016-01-01" : scan.END].index
    roots = {symbol: iv for panel, _, iv, symbol in series if panel != "C"}
    stock_roots = [symbol for panel, _, _, symbol in series if panel == "C"]

    def observe(symbol: str) -> pd.DataFrame:
        index = roots.get(symbol, "ATM IV")
        if symbol in scan.CRYPTO:
            estimates = _dvol(symbol)
        elif index == "ATM IV":
            spot = joint.underlying(symbol, prices)
            vol = _stock_volatility(symbol, calendar)
            # Select month-ends before dropping missing slopes. Never substitute an earlier day.
            estimates = joint.slopes(joint.increments(spot, vol)).reindex(calendar)
        else:
            asset = scan.REFS[index]
            column = asset + " Index"
            if column not in prices:
                column = asset + " US Equity"
            estimates = joint.slopes(joint.increments(prices[column], vols[index + " Index"] / 100))
        month_ends = scan.month_ends(index, estimates)
        rows = scan.observations(symbol, index, month_ends)
        print(f"{symbol}: {len(rows)} scheduled month-ends", flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=workers) as pool:
        indices = pd.concat(pool.map(observe, roots), ignore_index=True)
        stocks = pd.concat(pool.map(observe, stock_roots), ignore_index=True)
    (output / "atm30").mkdir(parents=True, exist_ok=True)
    indices.assign(proxy=False).to_csv(output / "monthly_panel.csv", index=False)
    stocks.to_csv(output / "atm30" / "monthly_detail.csv", index=False)
