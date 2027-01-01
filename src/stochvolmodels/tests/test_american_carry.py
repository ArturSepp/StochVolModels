"""Sequential exercise-adjusted parity and final-curve replay."""

from dataclasses import replace

import numpy as np
import pytest

from stochvolmodels.calibration.american_classical import (
    CarryBootstrap, _consensus, bootstrap_carry, deamericanise,
)
from stochvolmodels.data.american import Dividend, RateCurve
from stochvolmodels.fitters.american_quotes import AmericanQuote, parity_forward
from stochvolmodels.tests.test_american_inversion import _market, _points


def test_premium_signs() -> None:
    def forward(c: float, p: float) -> float:
        return parity_forward(101., .96, 7., 8., c, p)

    base = forward(.11, .26)
    np.testing.assert_allclose(
        [forward(.11, .29) - base, forward(.14, .26) - base],
        [.03 / .96, -.03 / .96], atol=2e-14, rtol=0,
    )


def test_robust_selection() -> None:
    estimate, spread = _consensus([.01, .01, .011, .012, .4])
    assert estimate == .011
    assert spread == pytest.approx(1.4826 * .001 / np.sqrt(5))
    assert _consensus([-.02, .02])[1] > .01


def test_unsupported_and_comparator_fallback() -> None:
    quotes = [
        AmericanQuote("1", .25, 105., 'C', 1., 1.5),
        AmericanQuote("2", .25, 105., 'P', 5., 6.),
        AmericanQuote("3", .25, 110., 'C', 1., 2.),
    ]
    fit = bootstrap_carry(_market(), quotes)
    assert fit.market is None
    assert {p.status for p in fit.pairs} == {"bid_at_or_below_intrinsic", "missing_side"}
    assert fit.segments[0].source == "unsupported"
    other = bootstrap_carry(_market(), quotes, CarryBootstrap(paper_fallback=True))
    assert other.market.income.integral(2.) == 0.
    assert other.segments[0].source == "paper_zero"


@pytest.mark.slow
def test_flat_recovery_and_parity() -> None:
    market = _market()
    quotes = _points(market, (.25, .5, 1., 2.), (100., 105.))
    out = deamericanise(
        replace(market, income=RateCurve((2.,), (0.,))), quotes[::-1],
        bootstrap=CarryBootstrap(),
    )
    assert len(out.expiries) == 4 and len(out.carry.pairs) == 8
    for e, rate in zip(out.expiries, market.income.rates, strict=True):
        t = e.ttm
        print("flat", t, e.rate, e.state.forward, e.forward_dispersion)
        assert e.source == "inferred"
        assert abs(e.state.forward / market.at(t).forward - 1) <= 1e-4
        assert abs(e.rate - rate) <= 5e-4
        assert e.cumulative == pytest.approx(out.carry.market.income.integral(t))
        assert e.forward_dispersion <= 1e-4 * market.spot
    for r in out.rows:
        assert r.mid.status == "ok" and abs(r.mid.residual) <= 1e-7 * market.spot
        assert abs(r.mid.sigma - .22) <= .1e-4
        assert abs(r.parity_residual) <= 1e-4 * market.spot
        assert r.pair_forward == pytest.approx(
            r.expiry.state.forward + r.parity_residual / r.expiry.state.discount,
        )


@pytest.mark.slow
def test_skips_bridge_then_extrapolate() -> None:
    market = replace(_market(), income=RateCurve((2.,), (.01,)))
    quotes = _points(market, (.5,), (100., 105.))
    quotes += _points(market, (.25, 1.), (100.,))[::2]
    result = bootstrap_carry(market, quotes)
    assert [s.source for s in result.segments] == ["bridged", "inferred", "extrapolated"]
    np.testing.assert_allclose(result.market.income.rates, .01, atol=5e-4, rtol=0)
    assert result.market.income.integral(2.) == pytest.approx(2 * result.segments[1].rate)


@pytest.mark.slow
def test_later_income_revalues_earlier_cash_floor() -> None:
    market = replace(_market(), dividends=(Dividend(.7, 5.),))
    quotes = _points(market, (.25, 1.), (100., 105.))
    fit = bootstrap_carry(market, quotes)
    assert all(s.source == "inferred" for s in fit.segments)
    previous = [p for p in fit.pairs if p.ttm == .25]
    assert len(previous) == 2 and all(p.status == "ok" for p in previous)
    assert max(abs(p.final_call_error - p.call_error) for p in previous) > 1e-8
    assert all(np.isfinite(p.final_put_error) for p in previous)


def test_eight_closest_pairs_break_ties_by_strike() -> None:
    from stochvolmodels.calibration.american_classical import _rank_pairs

    rows = []
    for k in range(104, 94, -1):
        gap = abs(k - 100)
        for side, mid in [('C', 9. + gap), ('P', 9.)]:
            rows.append((AmericanQuote(f"{side}{k}", .25, k, side, mid - .25, mid + .25), "ok"))
    ordered, _ = _rank_pairs(.25, rows, 100.)
    assert [r.strike for r in ordered if r.status == "selected"] == [
        100, 99, 101, 98, 102, 97, 103, 96,
    ]
    assert [r.strike for r in ordered if r.status == "rank_limit"] == [104, 95]


@pytest.mark.parametrize("fallback,paired", [(False, True), (True, True), (True, False)])
def test_api_inadmissible_carry_trial(fallback: bool, paired: bool) -> None:
    """The supplied income admits a cash payment which a zero yield cannot support."""
    market = replace(_market(), rates=RateCurve((2.,), (0.,)),
                     income=RateCurve((2.,), (-.02,)), dividends=(Dividend(1., 101.),))
    assert 0. < market.at(0.).pure_forward < 1.
    quotes = [AmericanQuote(side, .5, 100., side, 1., 1., True) for side in 'CP']
    if not paired:
        quotes = quotes[:1]
    result = deamericanise(market, quotes, bootstrap=CarryBootstrap(paper_fallback=fallback))
    assert result.carry.market is None and result.chain is None
    assert result.carry.pairs[0].status == ("invalid_trial" if paired else "missing_side")
    assert result.expiries[0].source == "unsupported" and result.expiries[0].state is None
    assert [r.quote for r in result.rows] == quotes
    assert all(r.status == "unsupported" and np.isnan(r.mid.sigma) for r in result.rows)


@pytest.mark.slow
def test_api_carry_pairs_share_rounded_expiry() -> None:
    """Rounding neighbours without a dividend form one interval in either input order."""
    market = _market()
    t = .25
    points = _points(market, (t,), (100., 105.))
    quotes = [replace(q, ttm=np.nextafter(t, 1.)) if q.optiontype == 'P' else q
              for q in reversed(points)]
    fit = bootstrap_carry(market, quotes)
    assert len(fit.segments) == 1 and fit.segments[0].ttm == t
    assert fit.segments[0].source == 'inferred' and fit.segments[0].converged == 2
    assert abs(fit.segments[0].rate - market.income.rates[0]) <= 5e-4
    assert all(p.status == 'ok' and np.isfinite(p.final_put_error) for p in fit.pairs)
