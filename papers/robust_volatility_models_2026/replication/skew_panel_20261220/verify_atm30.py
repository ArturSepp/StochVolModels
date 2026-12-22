"""Offline invariants and comparisons for the daily ATM history and frozen skew panel."""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from . import atm30 as atm
from . import joint_atm30 as joint


def numerical_checks():
    """An exact strike, exact expiry, asymmetric brackets, and missing wings."""
    rows = []
    stamp = pd.Timestamp("2025-02-03T21:00:00Z")
    for d, vol in [(20, 0.2), (40, 0.3)]:
        for k, side in [(-0.02, "P"), (0.01, "C")]:
            rows.append(
                dict(
                    exchange_time=stamp,
                    ttm=d / 365,
                    forward_price=100.0,
                    strike=100 * np.exp(k),
                    discount=0.99,
                    optiontype=side,
                    bid_iv=vol + k - 0.005,
                    ask_iv=vol + k + 0.005,
                    bid_price=1.0,
                    ask_price=1.02,
                )
            )
    test = pd.DataFrame(rows)
    z = atm.forward_atm(test)
    np.testing.assert_allclose(z.atm, [0.2, 0.3])
    result = atm.constant_maturity(z)
    np.testing.assert_allclose(result.atm30, np.sqrt((20 * 0.2**2 + 40 * 0.3**2) / 60))
    assert atm.constant_maturity(z.head(1)).empty
    assert atm.constant_maturity(z.tail(1)).empty
    assert atm.forward_atm(test[test.optiontype == "C"]).empty
    assert atm.forward_atm(test.assign(ask_iv=test.bid_iv + 0.031)).empty
    at_target = test.iloc[[0]].assign(ttm=30 / 365, strike=100, bid_iv=0.24, ask_iv=0.26)
    np.testing.assert_allclose(atm.constant_maturity(atm.forward_atm(at_target)).atm30, [0.25])


def regression_check(daily):
    """Recompute month-end beta and its HAC band by a matrix sandwich."""
    inc = daily.dropna(subset=["log_return", "change_atm30"])
    month = inc.groupby(inc.index.to_period("M")).tail(1).dropna(subset=["beta"])
    errors = []
    for date, row in month.iterrows():
        win = inc.loc[:date].tail(5 * joint.SPAN)
        x = np.column_stack([np.ones(len(win)), win.log_return])
        y = win.change_atm30.values
        weights = np.exp(np.log((joint.SPAN - 1) / (joint.SPAN + 1)) * np.arange(len(win))[::-1])
        inv = np.linalg.inv((x.T * weights) @ x)
        coef = inv @ (x.T @ (weights * y))
        resid = y - x @ coef
        u = (resid * weights)[:, None] * x
        meat = u.T @ u
        for lag in range(1, 6):
            term = u[lag:].T @ u[:-lag]
            meat += (1 - lag / 6) * (term + term.T)
        half = 1.96 * np.sqrt((inv @ meat @ inv.T)[1, 1])
        errors.append(
            np.max(
                np.abs(
                    np.array([coef[1], coef[1] - half, coef[1] + half])
                    - row[joint.BAND].values.astype(float)
                )
            )
        )
    assert max(errors) < 1e-10
    return max(errors)


def validate(dest, symbols):
    numerical_checks()
    daily = pd.read_csv(
        dest / "daily_detail.csv", index_col="date", parse_dates=True, float_precision="round_trip"
    )
    monthly = pd.read_csv(
        dest / "monthly_detail.csv",
        index_col="date",
        parse_dates=True,
        float_precision="round_trip",
    )
    original = pd.read_csv(
        atm.scan.OUT / "oca_history/stock_months.csv",
        index_col="date",
        parse_dates=True,
        float_precision="round_trip",
    )
    assert len(monthly) == 130 * len(symbols) and set(monthly.symbol) == set(symbols)
    checks = []
    assert set(daily.symbol) == set(original.symbol) == set(symbols)
    for symbol in symbols:
        d = daily.loc[daily.symbol.eq(symbol)]
        m = monthly.loc[monthly.symbol.eq(symbol)]
        old = original.loc[original.symbol.eq(symbol)]
        assert d.index.is_unique and d.index.max() == atm.scan.END
        assert m.index.equals(old.index)
        cols = [f"skew{i}_pp" for i in range(1, 5)]
        np.testing.assert_allclose(m[cols], old[cols], atol=1e-12, rtol=0, equal_nan=True)
        ok = m[cols].notna().all(axis=1) & m.beta.notna()
        assert ok.eq(m["class"].ne("unavailable")).all()
        assert m["class"].eq("positive").equals(m[cols].gt(0).all(axis=1) & m.low.gt(0))
        assert m["class"].eq("negative").equals(m[cols].lt(0).all(axis=1) & m.high.lt(0))
        assert d.atm30.notna().eq(d.status.eq("ok")).all()
        row = dict(symbol=symbol, regression_max_abs_error=regression_check(d))
        # Decreasing total variance is a diagnostic. Test exclusion without modifying the data.
        inv = d.inverted_total_variance.eq(True)
        alt = joint.slopes(joint.increments(d.spot, d.atm30.mask(inv)))
        om = joint.classify(m[["skew_class"]].join(alt))
        row.update(inverted=inv.sum(), removing_inversions_changed=m["class"].ne(om).sum())
        checks.append(row)
    report = pd.DataFrame(checks)
    report.to_csv(dest / "checks.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive-only", action="store_true")
    if cli.parse_args().archive_only:
        validate(atm.OUT / "archive_check", atm.SYMS)
    else:
        validate(atm.OUT, atm.SYMS)
