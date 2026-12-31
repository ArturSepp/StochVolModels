"""Bounded inversion, identifiable exact prices and failure diagnostics."""

from dataclasses import replace

import numpy as np
import pytest

from stochvolmodels.calibration.american_classical import (
    _bounded_root, deamericanise, invert_american,
)
from stochvolmodels.data.american import AmericanMarket, RateCurve
from stochvolmodels.fitters.american_quotes import AmericanQuote, american_quotes
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.american_local_vol import AmericanLocalVolPricer


def _market(spot: float = 100.) -> AmericanMarket:
    """Four prescribed interval yields, with no cash."""
    return AmericanMarket(
        spot, RateCurve((2.,), (.04,)),
        RateCurve((.25, .5, 1., 2.), (.005, .01, .0025, .015)), 2.,
    )


def _points(
    market: AmericanMarket, ttms: tuple[float, ...], strikes: tuple[float, ...],
    vol: float = .22,
) -> tuple[AmericanQuote, ...]:
    """Synthetic exact quotes in C,P order, one pair at each strike."""
    points = []
    for t in ttms:
        surface = LocalVolSurface([t], Grid1D.uniform(-1, 1, 3), [[vol] * 3])
        sides = ['C', 'P'] * len(strikes)
        ks = np.repeat(strikes, 2)
        prices = AmericanLocalVolPricer().price_slice(market, surface, t, ks, sides)
        points.extend(american_quotes(
            [f"{t}-{k}-{s}" for k, s in zip(ks, sides)], [t] * len(ks), ks, sides,
            prices=[p.american for p in prices],
        ))
    return tuple(points)


@pytest.mark.parametrize("scale", [.01, 1., 100.])
def test_identified_price_scaling(scale: float) -> None:
    market = _market(100. * scale)
    for q in _points(market, (.25,), (100. * scale,)):
        root = invert_american(market, q.ttm, q.strike, q.optiontype, q.mid)
        assert root.status == "ok" and root.bracket[0] <= .22 <= root.bracket[1]
        assert abs(root.sigma - .22) <= .1e-4
        assert abs(root.residual) <= 1e-7 * market.spot
        assert abs(q.mid - root.premium - root.european) <= 1e-12 * market.spot


def test_brackets_and_conditioning() -> None:
    for fn, status in (
        (lambda v: (v - .07) * (v - .45), "multiple_brackets"),
        (lambda v: v + 1., "no_bracket"),
        (lambda v: v - 2., "volatility_limit"),
        (lambda v: (v - .24) * 1e-9, "small_slope"),
    ):
        result = _bounded_root(fn, 100., (.01, 2.))
        assert result.status == status and np.isnan(result.sigma)
    with pytest.raises(ValueError):
        _bounded_root(lambda v: v, 100., (.5, .1))


def test_plateau_and_unattainable_target() -> None:
    market = _market()
    for price, status in [(20., "intrinsic_plateau"), (19., "below_intrinsic"),
                          (201., "no_bracket")]:
        result = invert_american(market, .25, 120., 'P', price)
        assert result.status == status and np.isnan(result.sigma)


def test_input_order_one_sided_and_rejected_rows() -> None:
    with pytest.raises(ValueError):
        american_quotes(["a"], [.25], [100], ['C'], bids=[2.], asks=[3.], prices=[2.5])
    with pytest.raises(ValueError):
        american_quotes(["a"], [.25], [100], [], prices=[2.5])
    p = _points(_market(), (.25,), (100.,))[1]
    quotes = (replace(p, quote_id='d', strike=90.), p, replace(p, quote_id='d', strike=95.),
              AmericanQuote("z", .25, 110., 'C', 0., 1.),
              AmericanQuote("x", .25, 105., 'C', 4., 3.),
              AmericanQuote("n", .25, 115., 'P', np.nan, 3.),
              AmericanQuote("l", .25, 120., 'C', 1., 1.))
    out = deamericanise(_market(), quotes)
    assert [r.quote.quote_id for r in out.rows] == [q.quote_id for q in quotes]
    assert [r.status for r in out.rows] == [
        "duplicate_id", "point", "duplicate_id", "invalid_price",
        "crossed", "invalid_price", "locked",
    ]
    assert np.isnan(out.rows[1].parity_residual)
    assert out.chain is None and out.expiries[0].source == "supplied"
