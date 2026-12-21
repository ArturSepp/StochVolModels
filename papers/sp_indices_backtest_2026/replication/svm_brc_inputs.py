"""Dated Bloomberg inputs and local-session evidence for the USD BRC proxy."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as calendars

from stochvolmodels.products.barrier_reverse_convertible import TouchState

NAMES = ("SPX", "SX5E", "NKY")
VENUES = ("NYSE", "EUREX", "JPX")
TENORS = (7, 30, 90, 180, 360)
STRIKES = (80, 90, 100, 110, 120)
VOL_COLS = [f"{n}_180_{k}" for n in NAMES for k in STRIKES]
FWD_COLS = [f"{n}_{d}_F" for d in TENORS for n in NAMES]
TIERS = {"low_60": (.60, True), "medium_70": (.70, True),
         "high_80": (.80, True), "maturity_70": (.70, False)}
SWITCH = pd.Timestamp("2020-10-19")
SSPA_START = pd.Timestamp("2024-08-30")


def file_hash(path):
    with Path(path).open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_panel(path):
    panel = pd.read_csv(path, index_col="date", parse_dates=True).sort_index()
    if panel.index.has_duplicates or panel.index.hasnans:
        raise ValueError(f"Invalid observation dates in {path}")
    return panel


def sessions(start, end):
    return {n: calendars.get_calendar(v).valid_days(start, end).tz_localize(None)
            for n, v in zip(NAMES, VENUES)}


def joint_days(local):
    joint = local[NAMES[0]]
    for name in NAMES[1:]:
        joint = joint.intersection(local[name])
    return joint.sort_values()


def weekly_risk(raw, joint):
    """Close-of-Friday EWMA on observed one-week returns. Zero-mean covariance, span 52."""
    from qis.models.linear.ewm import compute_ewm_covar_tensor

    cols = [*NAMES, "EURUSD", "USDJPY"]
    prices = raw.reindex(joint)[cols].dropna()
    prices = prices.where(prices.gt(0)).dropna()
    prices["USDJPY"] = 1 / prices["USDJPY"]
    weekly = prices.resample("W-FRI").last()
    returns = np.log(weekly).diff().dropna()
    if len(returns) < 52:
        return {}
    covs = compute_ewm_covar_tensor(returns.to_numpy(), span=52)
    result = {}
    for i in range(51, len(returns)):
        cov = covs[i]
        sigma = np.sqrt(np.diag(cov))
        if not np.isfinite(sigma).all() or (sigma <= 0).any():
            continue
        corr = cov / np.outer(sigma, sigma)
        result[returns.index[i]] = (0.6 * corr[:3, :3] + 0.4 * np.ones((3, 3)),
                                    np.r_[0., np.sqrt(52) * sigma[3:]],
                                    np.array([0., corr[1, 3], corr[2, 4]]))
    return result


@dataclass
class MarketHistory:
    raw: pd.DataFrame
    panel: pd.DataFrame
    sources: pd.DataFrame
    local: dict
    rolls: pd.Series
    first_smile: pd.Timestamp
    cache_hash: str


def load_market(cache, carry_days=5):
    path = Path(cache) / "market.csv"
    raw = read_panel(path)
    local = sessions(raw.index.min(), raw.index.max() + pd.DateOffset(months=15))
    calendar = joint_days(local)
    dates = calendar[calendar <= raw.index.max()]
    rolls = pd.Series(calendar, index=calendar.to_period("M")).groupby(level=0).last()
    exact = raw.reindex(dates)[[*NAMES, *VOL_COLS, *(f"{n}_180_F" for n in NAMES)]]
    first = exact.where(exact.gt(0)).dropna().index.min()
    if pd.isna(first):
        raise ValueError("Cache has no complete observed six-month basket")
    quotes = raw[[*VOL_COLS, *FWD_COLS, "USD_FF_OIS_1Y", "USD_OIS_1Y"]].copy()
    positive = [*VOL_COLS, *FWD_COLS]
    quotes[positive] = quotes[positive].where(quotes[positive] > 0)
    quotes = quotes.replace([np.inf, -np.inf], np.nan)
    days = pd.date_range(raw.index[0], raw.index[-1])
    quotes = quotes.reindex(days)
    sources = pd.DataFrame({c: quotes.index.to_series().where(quotes[c].notna()) for c in quotes})
    if carry_days:
        sources = sources.ffill(limit=carry_days)
        quotes = quotes.ffill(limit=carry_days)
    panel, sources = quotes.reindex(dates), sources.reindex(dates)
    panel["rate"] = panel["USD_OIS_1Y"].where(dates >= SWITCH, panel["USD_FF_OIS_1Y"]) / 100.
    sources["rate"] = sources["USD_OIS_1Y"].where(dates >= SWITCH, sources["USD_FF_OIS_1Y"])
    panel[list(NAMES)] = raw.reindex(dates)[list(NAMES)]
    return MarketHistory(raw, panel, sources, local, rolls, first, file_hash(path))


def local_touch_history(issue, final, initial, lows, local, barrier):
    """Post-issue local sessions only. A positive touch dominates gaps, even on another market's holiday."""
    dates = pd.date_range(issue + pd.Timedelta(days=1), final)
    evidence = lows.reindex(dates)
    known = np.zeros(len(dates), dtype=bool)
    missing = np.zeros(len(dates), dtype=bool)
    for j, n in enumerate(NAMES):
        low = evidence[n + "_PX_LOW"].to_numpy()
        close = evidence[n + "_PX_LAST"].to_numpy()
        good_close = np.isfinite(close) & (close > 0)
        good_low = np.isfinite(low) & (low > 0) & (~good_close | (low <= close))
        threshold = initial[j] * barrier
        known |= (good_low & (low <= threshold)) | (good_close & (close <= threshold))
        missing |= (dates.isin(local[n]) | good_close) & ~good_low
    hit = np.flatnonzero(known)
    gap = np.flatnonzero(missing)
    return (dates[hit[0]] if len(hit) else None, dates[gap[0]] if len(gap) else None)


def touch_at(asof, hit, gap):
    if hit is not None and asof >= hit:
        return TouchState.HIT
    if gap is not None and asof >= gap:
        return TouchState.UNRESOLVED
    return TouchState.CLEAR


def forward_curve(row, max_days):
    """Log-linear native outrights, with the last observed forward slope to the payment horizon."""
    observed = row[FWD_COLS].to_numpy(dtype=float).reshape(len(TENORS), len(NAMES))
    levels = np.vstack([row[list(NAMES)].to_numpy(dtype=float), observed])
    if not np.isfinite(levels).all() or np.any(levels <= 0):
        raise ValueError("Missing native spot or forward pillar")
    times = np.array([0, *TENORS], float)
    if max_days > times[-1]:
        slope = np.log(levels[-1] / levels[-2]) / (times[-1] - times[-2])
        levels = np.vstack([levels, levels[-1] * np.exp(slope * (max_days-times[-1]))])
        times = np.r_[times, max_days]
    return times/365., levels
