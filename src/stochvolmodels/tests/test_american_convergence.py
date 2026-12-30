"""Independent tree and split quadrature checks of early exercise in price bp.

The mesh comparison covers the raw backward Euler values and their paired premium.
The reference engines have no shared grid, obstacle, dividend or curve code.
"""

import numpy as np
from numba import njit
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr

from stochvolmodels.data.american import AmericanMarket, Dividend, RateCurve
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.american_local_vol import AmericanLocalVolPricer, Exercise


@njit
def _tree(n: int, strike: float, t: float, rate: float, sign: int, split: int) -> float:
    """CRR in equal increments of integrated variance, unequal calendar steps."""
    h = .2 * np.sqrt(t / n)
    up, down = np.exp(h), np.exp(-h)
    payoff = np.maximum(0., sign * (100 * np.exp(h * np.arange(-n, n + 1)) - strike))
    prices = payoff[::2].copy()
    for i in range(n - 1, -1, -1):
        dt = t / n
        if i >= n // 2:
            dt *= 4 / (split if i < n // 2 + split * (n // 16) else 8 - split)
        discount = np.exp(-rate * dt)
        high = (1 - discount * down) / (up - down)
        low = discount - high
        for j in range(i + 1):
            prices[j] = max(payoff[n + 2*j - i], low * prices[j] + high * prices[j + 1])
    return prices[0]


def _cash_integral() -> tuple[float, float]:
    """Indifference-split quadrature, with exercise just before the cash event."""
    discount = np.exp(-.025)
    sd = .2 * np.sqrt(.5)

    def payoffs(z: float) -> tuple[float, float]:
        spot = (100 - 5 * discount) * np.exp(.015 + sd * z)
        d1 = np.log(spot / 100) / sd + .035 / sd
        call = spot * ndtr(d1) - 100 * discount * ndtr(d1 - sd)
        return spot + 5 - 100, call

    def integrand(z: float, index: int) -> float:
        return discount * payoffs(z)[index] * np.exp(-.5 * z**2) / np.sqrt(2 * np.pi)

    root = brentq(lambda z: payoffs(z)[0] - payoffs(z)[1], -10., 10.)
    european = quad(integrand, -12, 12, args=(1,), epsabs=1e-12, epsrel=1e-12)[0]
    american = sum(quad(integrand, a, b, args=(i,), epsabs=1e-12, epsrel=1e-12)[0]
                   for a, b, i in [(-12, root, 1), (root, 12, 0)])
    return european, american


def _case(
    t: float, strike: float, rate: float, side: str, split: int = 4,
    cash: bool = False, specified: bool = False,
) -> np.ndarray:
    """Return coarse, medium, fine and expanded-domain prices at spot 100."""
    market = AmericanMarket(
        100, RateCurve((t,), (rate,)), RateCurve((t,), (0.,)), t,
        (Dividend(.5, 5.),) if cash else (),
    )
    grid = Grid1D.uniform(-1, 1, 3)
    vols = np.sqrt([.04, .01 * split, .01 * (8 - split)])
    surface = LocalVolSurface([.5 * t, .75 * t, t], grid, np.repeat(vols[:, None], 3, 1))
    rows = []
    for nodes, steps, width in [(201, 128, 1.), (401, 256, 1.), (801, 512, 1.), (801, 512, 1.5)]:
        price = AmericanLocalVolPricer(nodes, steps, width).price(
            market, surface, t, strike, side,
            exercise=Exercise.SPECIFIED if specified else Exercise.AMERICAN,
            exercise_times=(.5,) if specified else (),
        )
        rows.append([price.raw_european, price.raw_american, price.american,
                     price.premium, price.european])
    return np.array(rows)


def _check(rows: np.ndarray, european: float, american: float, no_exercise: bool) -> None:
    """One price bp at spot 100 equals 0.01 currency units."""
    np.testing.assert_allclose(rows[2, 0], european, atol=.005, rtol=0)
    np.testing.assert_allclose(rows[2, 1], american, atol=.01, rtol=0)
    np.testing.assert_allclose(rows[[1, 3], 1], rows[2, 1], atol=.005, rtol=0)
    np.testing.assert_allclose(rows[0, 2], american, atol=.005, rtol=0)
    np.testing.assert_allclose(rows[2, 2], american, atol=.002, rtol=0)
    if no_exercise:
        assert np.max(np.abs(rows[:, 3])) <= .001


@pytest.mark.slow
@pytest.mark.parametrize("rate", [0., .05])
@pytest.mark.parametrize("t", [.25, 1.])
@pytest.mark.parametrize("strike", [80., 100., 120.])
@pytest.mark.parametrize("side", ["P", "C"])
def test_reference_matrix(rate: float, t: float, strike: float, side: str) -> None:
    sign = 1 if side == "C" else -1
    sd = .2 * np.sqrt(t)
    d1 = (np.log(100. / strike) + (rate + .02) * t) / sd
    eu = sign * (100 * ndtr(sign * d1) - strike * np.exp(-rate*t) * ndtr(sign*(d1-sd)))
    am = _tree(8192, strike, t, rate, sign, 4)
    _check(_case(t, strike, rate, side), eu, am, side == "C" or rate == 0)


@pytest.mark.slow
def test_timing_order_and_mesh() -> None:
    prices = []
    for split, expected in zip([1, 4, 7], [6.0010, 6.0903, 6.2515], strict=True):
        coarse = _tree(4096, 100., 1., .05, -1, split)
        ref = _tree(8192, 100., 1., .05, -1, split)
        assert abs(coarse - ref) < .001
        assert abs(ref - expected) < .00005
        rows = _case(1., 100., .05, "P", split)
        _check(rows, 5.57352602, ref, False)
        prices.append(rows[:, 2])
    assert np.all(np.diff(prices, axis=0) > 0)


@pytest.mark.parametrize("specified", [True, False], ids=["single", "american"])
def test_cash_call(specified: bool) -> None:
    eu, am = _cash_integral()
    np.testing.assert_allclose([eu, am, am - eu], [7.57735638, 7.92511761, .34776124],
                               atol=1e-7, rtol=0)
    _check(_case(1., 100., .05, "C", cash=True, specified=specified), eu, am, False)
