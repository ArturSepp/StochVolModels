"""Autocall cash-flow, analytical, simulation and quadrature regression checks."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from stochvolmodels.pricers.autocall import price_autocall
from stochvolmodels.products.autocall import AutocallTerms


def test_contractual_memory_and_thresholds():
    """Observe sharp barriers even when the pricing model has a hedge band."""
    terms = AutocallTerms(observation_times=[0.1, 0.3], coupon_years=[0.75, 1.0],
                          call_barriers=[1.0, 0.95])
    paths = [[1.0, 0.3], [0.99, 0.95], [0.99, 0.94], [0.99, 0.60], [0.99, 0.59]]
    index, cash = terms.redemption(paths, 0.16)
    np.testing.assert_array_equal(index, [0, 1, 1, 1, 1])
    np.testing.assert_allclose(cash, [1.12, 1.16, 1.00, 1.00, 0.59])


def test_single_date_matches_digital_and_asset_or_nothing():
    """One remaining fixing has an exact truncated lognormal solution."""
    terms = AutocallTerms(observation_times=[0.5], coupon_years=[6])
    spot = np.array([0.42, 0.60, 0.72, 1.0, 1.3])
    prices = price_autocall(terms, spot, [0.975], volatility=0.18, decrement=0.02)
    sd = 0.18 * np.sqrt(0.5)
    mu = np.log(spot) - 0.02 * 0.5 - 0.5 * sd**2
    d = (np.log(0.6) - mu) / sd
    loss = ndtr(d) - spot * np.exp(-0.01) * ndtr(d - sd)
    np.testing.assert_allclose(prices.principal, 0.975 * (1 - loss), rtol=0, atol=2e-13)
    np.testing.assert_allclose(prices.annuity, 0.975 * 6 * ndtr(mu / sd), rtol=0, atol=2e-13)


@pytest.mark.parametrize("spot", [0.58, 0.99])
def test_near_fixing_overhedge_by_adaptive_integration(spot):
    """Integrate the exact tapered contract against a standard Gaussian independently."""
    t = 1 / 365
    terms = AutocallTerms(observation_times=[t], coupon_years=[2.0])
    result = price_autocall(terms, spot, [0.9999], volatility=0.23, overhedge=0.03)
    sd = 0.23 * np.sqrt(t)
    mu = np.log(spot) - 0.5 * sd**2

    def integrand(z):
        x = np.exp(mu + sd * z)
        hit = np.clip((x - 0.97) / 0.03, 0, 1)
        loss = (1 - x) * np.clip((0.60 - x) / 0.03, 0, 1)
        return (1 - loss + 0.30 * hit) * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)

    knots = (np.log([0.57, 0.6, 0.97, 1.0]) - mu) / sd
    expected = quad(integrand, -11, 11, points=knots[np.abs(knots) < 11], epsabs=1e-13)[0]
    assert result.pv(0.15) == pytest.approx(0.9999 * expected, abs=2e-13)


@pytest.mark.parametrize("width", [0.0, 0.03])
def test_irregular_dates_against_independent_path_simulation(width):
    """Compare the discounted payout to a direct simulation with randomized hedge triggers."""
    t = np.array([0.12, 0.32, 1.35, 1.36, 2.7])
    accrual = np.array([0.5, 0.75, 1.75, 1.76, 3.1])
    calls = np.array([1.05, 1.02, 1.0, 0.98, 0.9])
    terms = AutocallTerms(observation_times=t, coupon_years=accrual, call_barriers=calls)
    df = np.exp(-0.046 * t - 0.001 * t**2)
    price = price_autocall(terms, 0.92, df, volatility=0.24, decrement=0.02, overhedge=width)
    rng = np.random.default_rng(732)
    dt = np.diff(t, prepend=0)
    increments = rng.normal(size=(180_000, len(t))) * (0.24 * np.sqrt(dt))
    paths = 0.92 * np.exp(increments.cumsum(1) - (0.02 + 0.24**2 / 2) * t)
    trigger = paths >= calls - width * rng.random(paths.shape)
    called = trigger.any(axis=1)
    when = np.where(called, trigger.argmax(axis=1), len(t) - 1)
    knock_in = paths[:, -1] < 0.6 - width * rng.random(len(paths))
    final = np.where(knock_in, paths[:, -1], 1.0)
    cash = df[when] * np.where(called, 1 + 0.14 * accrual[when], final)
    error = cash.std(ddof=1) / np.sqrt(len(cash))
    assert abs(price.pv(0.14) - cash.mean()) < 5 * error
    assert np.all(price.first_call >= 0)
    assert price.first_call.sum() + price.terminal_loss <= 1


def test_monthly_and_annual_quotes_and_grid_convergence():
    """Changing coupon frequency must preserve the annual quotation convention."""
    for frequency in (1, 2, 4, 12):
        years = np.arange(1, 6 * frequency + 1) / frequency
        times = np.rint(365 * years) / 365
        terms = AutocallTerms(observation_times=times, coupon_years=years)
        args = dict(volatility=0.18, decrement=0.02, overhedge=0.03)
        price = price_autocall(terms, 1.0, np.exp(-0.04 * times), **args)
        fine = price_autocall(terms, 1.0, np.exp(-0.04 * times), order=24, **args)
        coupon = price.issue_coupon(0.985)
        assert price.pv(coupon) == pytest.approx(0.985, abs=1e-14)
        assert price.pv(price.issue_coupon()) == pytest.approx(1.0, abs=1e-14)
        assert coupon == pytest.approx(fine.issue_coupon(0.985), abs=1e-11)
        np.testing.assert_allclose(price.first_call, fine.first_call, rtol=0, atol=1e-12)
        if frequency == 1:
            assert coupon == pytest.approx(0.1654313163131, abs=1e-11)
        if frequency == 12:
            assert coupon == pytest.approx(0.124294, abs=1e-6)


def test_batch_spots_curves_and_memory():
    """Check the public scenario broadcasting and the impact of two missed annual coupons."""
    t = np.array([0.43, 1.43, 2.40])
    curves = np.exp(-np.array([0.04, -0.01, 0.008])[:, None] * t)
    spots = np.array([0.81, 1.14])
    terms = AutocallTerms(observation_times=t, coupon_years=[3, 4, 5])
    batch = price_autocall(terms, spots[:, None], curves, volatility=0.2, overhedge=0.03)
    assert batch.first_call.shape == (2, 3, 3)
    for i, spot in enumerate(spots):
        for j, df in enumerate(curves):
            single = price_autocall(terms, spot, df, volatility=0.2, overhedge=0.03)
            assert batch.pv(0.1)[i, j] == pytest.approx(single.pv(0.1), abs=1e-12)
    fresh = AutocallTerms(observation_times=t, coupon_years=[1, 2, 3])
    new = price_autocall(fresh, spots[:, None], curves, volatility=0.2, overhedge=0.03)
    memory = 0.2 * (batch.first_call * curves).sum(-1)
    np.testing.assert_allclose(batch.pv(0.1) - new.pv(0.1), memory)


@pytest.mark.parametrize("times,accrual", [
    ([], []), ([1, 1], [1, 2]), ([0], [1]), ([np.inf], [1]), ([1], [1, 2]),
    ([1, 2], [2, 1]), ([1], [np.nan]), ([1], [0]),
])
def test_invalid_schedule(times, accrual):
    """Require a future fixing and a cumulative coupon entitlement for every date."""
    with pytest.raises(ValueError):
        AutocallTerms(observation_times=times, coupon_years=accrual)


def test_invalid_market_and_guarded_quotes():
    """Reject invalid curves, overlapping hedge bands and undefined issue quotes."""
    terms = AutocallTerms(observation_times=[1], coupon_years=[1])
    for spot, df, vol, width in [(0, [1], .2, 0), (1, [1, 1], .2, 0), (1, [1], 0, 0),
                                 (1, [0], .2, 0), (1, [1], .2, .5), (1, [1], .2, -.1)]:
        with pytest.raises(ValueError):
            price_autocall(terms, spot, df, volatility=vol, overhedge=width)
    low = price_autocall(terms, 0.01, [0.98], volatility=0.01)
    with pytest.raises(ValueError, match="annuity"):
        low.issue_coupon()
    with pytest.raises(ValueError, match="annual_coupon"):
        low.pv(np.nan)
