"""Exercise benchmarks independent of the production obstacle and pair root."""

from dataclasses import replace

from numba import njit
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtr

from stochvolmodels.calibration.american_classical import (
    CarryBootstrap, bootstrap_carry, deamericanise, invert_american,
)
from stochvolmodels.data.american import AmericanMarket, Dividend, RateCurve
from stochvolmodels.fitters.american_quotes import american_quotes
from stochvolmodels.tests.test_american_convergence import _cash_integral
from stochvolmodels.tests.test_american_inversion import _market, _points


@njit(cache=True)
def _tree(t: float, k: float, sign: int, n: int, vol: float, first: float) -> float:
    """CRR in spot, varying probability at the quarter-year drift change."""
    dt = t / n
    up = np.exp(vol * np.sqrt(dt))
    down = 1. / up
    discount = np.exp(-.04 * dt)
    levels = 100. * np.exp(vol * np.sqrt(dt) * (2 * np.arange(n + 1) - n))
    values = np.maximum(0., sign * (levels - k))
    for i in range(n - 1, -1, -1):
        q = first if (i + .5) * dt < .25 else .01
        p = (np.exp((.04 - q) * dt) - down) / (up - down)
        for j in range(i + 1):
            levels[j] *= up
            hold = discount * ((1 - p) * values[j] + p * values[j + 1])
            values[j] = max(sign * (levels[j] - k), hold)
    return values[0]


def _european(f: float, k: float, t: float, sign: int) -> float:
    """Analytic Black without using the converter's pricing library."""
    sd = .22 * np.sqrt(t)
    d = np.log(f / k) / sd + .5 * sd
    return np.exp(-.04 * t) * sign * (f * ndtr(sign * d) - k * ndtr(sign * (d - sd)))


@pytest.mark.slow
def test_tree_inversion_and_forward() -> None:
    quotes = []
    expected = []
    for t in (.25, .5):
        f = 100. * np.exp(.035 * .25 + .03 * (t - .25))
        for k in (100., 105.):
            for side, sign in [('C', 1), ('P', -1)]:
                coarse, fine = [_tree(t, k, sign, n, .22, .005) for n in (2048, 4096)]
                print("CRR", t, k, side, coarse, fine)
                assert abs(coarse - fine) <= .02
                quotes.extend(american_quotes(
                    [f"{t}-{k}-{side}"], [t], [k], [side], prices=[fine],
                ))
                expected.append((f, _european(f, k, t, sign)))
    out = deamericanise(_market(), quotes, bootstrap=CarryBootstrap())
    for row, (f, pv) in zip(out.rows, expected, strict=True):
        assert row.mid.status == "ok" and row.expiry.source == "inferred"
        errors = (100 * (row.mid.european - pv), 1e4 * (row.mid.ordinary_iv - .22),
                  1e4 * (row.expiry.state.forward / f - 1))
        print("tree bp", row.quote.quote_id, *errors)
        assert np.all(np.abs(errors) <= [2., 5., 3.])


@pytest.mark.slow
def test_independent_profile() -> None:
    call, put = (_tree(.25, 100., s, 4096, .22, .005) for s in (1, -1))
    errors = []
    for q in (-.005, 0., .005, .01, .015):
        vol = brentq(lambda v: _tree(.25, 100., 1, 1024, v, q) - call, .12, .32)
        errors.append(_tree(.25, 100., -1, 1024, vol, q) - put)
        print("profile", q, vol, errors[-1])
    assert np.argmin(np.abs(errors)) == 2
    assert errors[1] < 0 < errors[3]


def test_cash_integral_known_carry() -> None:
    market = AmericanMarket(
        100., RateCurve((1.,), (.05,)), RateCurve((1.,), (0.,)), 1., (Dividend(.5, 5.),),
    )
    pv, price = _cash_integral()
    result = invert_american(market, 1., 100., "C", price)
    print("cash integral", pv, price, result.european, result.sigma)
    assert result.status == "ok"
    assert abs(result.european - pv) <= .02
    assert abs(result.sigma - .2) <= 5e-4


@pytest.mark.slow
def test_sequential_cash_bias() -> None:
    market = replace(
        _market(), income=RateCurve((2.,), (.01,)), dividends=(Dividend(.2, 1.), Dividend(.7, 1.)),
    )
    quotes = _points(market, (.1, .5, 1.), (100., 105.))
    fit = bootstrap_carry(market, quotes)
    for segment in fit.segments:
        assert segment.source == "inferred"
        t = segment.ttm
        print("cash bp", t, 1e4 * (segment.rate - .01),
              1e4 * (fit.market.at(t).forward / market.at(t).forward - 1))
    for q in quotes:
        known = invert_american(market, q.ttm, q.strike, q.optiontype, q.mid)
        assert known.status == "ok"
        assert abs(known.residual) <= 1e-7 * market.spot and abs(known.sigma - .22) <= .1e-4
