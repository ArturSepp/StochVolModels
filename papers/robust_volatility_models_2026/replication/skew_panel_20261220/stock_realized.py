"""Daily unannualized, regular-session realized variance from ThetaData five-minute bars."""

from __future__ import annotations

from hashlib import sha256
import exchange_calendars as xc
import numpy as np
import pandas as pd

from . import stock_bars as bars

OUT = bars.HERE / "results/atm30/quadratic/thetadata_5m"


def one_day(g, op, end):
    """First open to first close, then consecutive closes. No overnight return."""
    expected = pd.date_range(op, end, inclusive="left", freq="5min").tz_convert("UTC")
    assert len(expected) in (42, 78)
    index = g.index.tz_convert("UTC")
    keep = (index >= op) & (index < end)
    fields = g.loc[keep]
    info = dict(
        expected=len(expected),
        rows=len(fields),
        outside_session=int((~keep).sum()),
        empty_intervals=0,
        rv=np.nan,
    )
    if not expected.equals(fields.index.tz_convert("UTC").as_unit(expected.unit)):
        return dict(info, status="incomplete time grid")
    close = fields.close.to_numpy(dtype=float, copy=True)
    start = fields.open.iloc[0]
    empty = (fields["count"] == 0).to_numpy()
    info["empty_intervals"] = int(empty.sum())
    if empty.all():
        return dict(info, status="no trades")
    if not np.isfinite(start) or start <= 0 or empty[0]:
        return dict(info, status="no opening price")
    good = np.isfinite(close) & (close > 0)
    if not np.all(good[~empty]):
        return dict(info, status="invalid traded close")
    # A zero-trade bar within the session keeps the last traded price.
    # Never bridge a missing timestamp, an entire missing session or a night.
    if empty.any():
        close[empty] = np.nan
        close = pd.Series(close).ffill().to_numpy()
    levels = np.r_[start, close]
    r = np.diff(np.log(levels))
    rv = r @ r
    # Cross-check by taking ratios directly and by telescoping the returns.
    check = np.log(close[0] / start) ** 2 + np.sum(np.log(close[1:] / close[:-1]) ** 2)
    np.testing.assert_allclose(rv, check, rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(r.sum(), np.log(close[-1] / start), rtol=0, atol=2e-14)
    assert rv > 0 and np.isfinite(rv)
    info.update(
        status="ok",
        rv=rv,
        opening=start,
        closing=close[-1],
        max_abs_log_return=abs(r).max(),
        open_to_close=r.sum(),
        first_return=r[0],
    )
    return info


def build(symbol, index):
    schedule = xc.get_calendar("XNYS", start="2016-01-01", end="2025-02-01").schedule
    schedule = schedule.loc[bars.START : bars.DATES[symbol]]
    assert schedule.index.equals(index)
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = []
    audit = []
    for first, last, path in bars.months(symbol):
        if not path.is_file():
            raise FileNotFoundError(f"Run stock_bars.py for {path}")
        q = pd.read_parquet(path)
        assert q.symbol.eq(symbol).all() and q.venue.eq(bars.VENUE).all()
        assert q.timestamp.dt.tz_convert(bars.ZONE).dt.date.between(first, last).all()
        chunks.append(q)
        audit.append(
            dict(
                symbol=symbol,
                file=path.name,
                rows=len(q),
                sha256=sha256(path.read_bytes()).hexdigest(),
            )
        )
    raw = pd.concat(chunks, ignore_index=True).set_index("timestamp").sort_index()
    assert raw.index.is_unique and raw.index.is_monotonic_increasing
    days = raw.index.tz_convert(bars.ZONE).tz_localize(None).normalize()
    # The API may return placeholder rows even on market holidays.
    trading = days.isin(index)
    closed = raw.loc[~trading]
    assert closed["count"].eq(0).all() and closed.close.isna().all()
    raw = raw.loc[trading]
    days = days[trading]
    byday = {t: z for t, z in raw.groupby(days, sort=False)}
    records = []
    for day, s in schedule.iterrows():
        z = byday.get(day, raw.iloc[:0])
        records.append(dict(symbol=symbol, date=day, **one_day(z, s.open, s.close)))
    frame = pd.DataFrame(records).set_index("date")
    frame["used_in_fit"] = frame.rv.notna() & (frame.index < index[-1])
    assert frame.index.equals(index)
    assert frame.rv.notna().mean() > 0.95
    assert frame["rows"].sum() + frame.outside_session.sum() == len(raw)
    assert frame.status.eq("ok").equals(frame.rv.notna())
    pd.DataFrame(audit).to_csv(OUT / f"{symbol}_sources.csv", index=False)
    path = OUT / f"{symbol}_rv.csv"
    frame.to_csv(path)
    print(
        symbol,
        "prior sessions",
        len(frame) - 1,
        "used",
        int(frame.used_in_fit.sum()),
        "issues",
        frame[frame.status.ne("ok") | frame.empty_intervals.gt(0)][["status", "empty_intervals"]]
        .head(18)
        .to_string(),
        flush=True,
    )
    return frame.rv, path
