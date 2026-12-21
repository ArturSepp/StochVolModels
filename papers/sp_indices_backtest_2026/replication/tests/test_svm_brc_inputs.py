import numpy as np
import pandas as pd

from svm_brc_inputs import NAMES, local_touch_history, touch_at, weekly_risk
from stochvolmodels.products.barrier_reverse_convertible import TouchState


def test_weekly_covariance_fx_direction_and_asof():
    dates = pd.bdate_range("2011-01-03", periods=350)
    increments = np.random.default_rng(122).normal(0, 0.006, size=(len(dates), 5))
    increments[:, 4] += increments[:, 2]
    raw = pd.DataFrame(
        100 * np.exp(increments.cumsum(axis=0)),
        index=dates,
        columns=[*NAMES, "EURUSD", "USDJPY"],
    )
    complete = weekly_risk(raw, dates)
    cutoff = dates[-1] - pd.Timedelta(days=2)
    partial = weekly_risk(raw.loc[:cutoff], dates[dates <= cutoff])
    day = max(d for d in partial if d <= cutoff)
    assert day.weekday() == 4
    for full, short in zip(complete[day], partial[day]):
        np.testing.assert_allclose(full, short)
    returns = np.log(raw.resample("W-FRI").last().loc[:day]).diff().dropna()
    assert min(complete) == returns.index[51]
    cov = np.zeros((5, 5))
    for row in returns.to_numpy():
        cov = (51 * cov + 2 * np.outer(row, row)) / 53
    sigma = np.sqrt(cov.diagonal())
    corr = cov / np.outer(sigma, sigma)
    rho, fx, rfx = complete[day]
    np.testing.assert_allclose(rho, 0.6 * corr[:3, :3] + 0.4)
    np.testing.assert_allclose(fx, [0, np.sqrt(52) * sigma[3], np.sqrt(52) * sigma[4]])
    np.testing.assert_allclose(rfx, [0, corr[1, 3], -corr[2, 4]])


def test_native_market_touch_gap_and_absorbing_state():
    dates = pd.date_range("2021-01-04", periods=6)
    native = {n: dates[1:-1] for n in NAMES}
    native["SPX"] = dates[[1, 2, 4]]
    data = pd.DataFrame(
        {f"{n}_{field}": 100.0 for n in NAMES for field in ["PX_LOW", "PX_LAST"]},
        index=dates,
    )
    data.loc[dates[0], "SPX_PX_LOW"] = 20.0  # before issue close
    data.loc[dates[2], ["NKY_PX_LOW", "NKY_PX_LAST"]] = np.nan
    data.loc[dates[3], ["SPX_PX_LOW", "SPX_PX_LAST"]] = np.nan  # US closed
    data.loc[dates[3], "SX5E_PX_LOW"] = 70.0
    data.loc[dates[4], "SPX_PX_LOW"] = np.nan
    hit, gap = local_touch_history(
        dates[0], dates[-1], np.full(3, 100.0), data, native, 0.70
    )
    assert (hit, gap) == (dates[3], dates[2])
    assert [touch_at(d, hit, gap) for d in dates[1:5]] == [
        TouchState.CLEAR,
        TouchState.UNRESOLVED,
        TouchState.HIT,
        TouchState.HIT,
    ]
