"""Paired valuations, exercise schedules and the pure-stock European benchmark."""

from typing import Any

import numpy as np
import pytest

import vanilla_option_pricers as vop
from stochvolmodels.data.american import AmericanMarket, Dividend, RateCurve
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.american_local_vol import (
    AmericanLocalVolPricer, Exercise, PricingError,
)
from stochvolmodels.pricers.local_vol_pde_pricer import LocalVolPdePricer
from stochvolmodels.utils.config import OptionType


def _market(r: float = .05, q: float = 0., cash: float = 0.) -> AmericanMarket:
    return AmericanMarket(100., RateCurve((1.,), (r,)), RateCurve((1.,), (q,)), 1.,
                          (Dividend(.5, cash),) if cash else ())


def _flat() -> LocalVolSurface:
    return LocalVolSurface([1.], Grid1D.uniform(-1, 1, 3), [[.2, .2, .2]])


@pytest.mark.parametrize("ttm, expected", [(.01, 64), (.25, 64), (1., 128)])
def test_minimum_intervals_per_expiry(ttm: float, expected: int) -> None:
    """The floor is per expiry and does not replace a finer requested mesh."""
    result = AmericanLocalVolPricer().price(
        _market(), _flat(), ttm, 100., "P", diagnostics=True,
    )
    assert len(result.steps) == expected
    assert result.steps[-1].time == 0.


def test_immediate_exercise_floor_and_raw_premium() -> None:
    """Preserve both raw solves when the control variate falls below intrinsic."""
    engine = AmericanLocalVolPricer()
    args = _market(), _flat(), .25, 120., "P"
    am = engine.price(*args)
    assert am.american == 20.
    assert am.raw_american == 20.
    assert am.premium == am.raw_american - am.raw_european
    assert am.european + am.premium < 20.
    assert am.floor_adjustment == 20. - (am.european + am.premium)
    assert engine.price(*args, exercise=Exercise.SPECIFIED, exercise_times=(0.,)).american == 20.
    for mode, dates in [(Exercise.EUROPEAN, ()), (Exercise.SPECIFIED, (.125,))]:
        later = engine.price(*args, exercise=mode, exercise_times=dates)
        assert later.american == later.european + later.premium < 20.
        assert later.floor_adjustment == 0.


def test_control_variate_and_exercise_order() -> None:
    engine = AmericanLocalVolPricer(101, 48)
    args = _market(), _flat(), 1., 100., "P"
    eu = engine.price(*args, exercise=Exercise.EUROPEAN)
    one = engine.price(*args, exercise=Exercise.SPECIFIED, exercise_times=(.5,))
    two = engine.price(*args, exercise=Exercise.SPECIFIED, exercise_times=(.25, .5))
    am = engine.price(*args, quote_id="test", diagnostics=True)
    ref = vop.compute_bsm_vanilla_price(100 * np.exp(.05), 100., 1., .2, "P", np.exp(-.05))
    assert am.status == "ok" and am.quote_id == "test"
    assert eu.american == pytest.approx(ref, abs=1e-10)
    assert am.european == pytest.approx(ref, abs=1e-10)
    assert am.premium == am.raw_american - am.raw_european
    assert am.american == am.european + am.premium
    assert eu.american < one.american < two.american < am.american
    assert not one.steps and len(am.steps) == 64
    assert any(step.boundaries for step in am.steps)
    assert max(step.residual for step in am.steps) <= 1e-10 * 100
    assert all(not step.active.flags.writeable for step in am.steps)


@pytest.mark.parametrize("side", ["C", "P"])
def test_shape_and_spot_bounds(side: str) -> None:
    strikes = np.arange(85., 116., 5.)
    rows = AmericanLocalVolPricer(151, 64).price_slice(
        _market(cash=3.), _flat(), 1., strikes, [side] * 7,
    )
    signs = 1 if side == "C" else -1
    prices = np.array([p.american for p in rows])
    assert np.all(prices >= np.maximum(0., signs * (100. - strikes)) - .001)
    assert np.all(prices >= np.array([p.european for p in rows]) - 1e-9)
    assert np.min(-signs * np.diff(prices)) >= -1e-9
    assert np.min(np.diff(prices, n=2)) >= -1e-9


def test_smile_shifted_density_and_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    market = _market(cash=4.)
    surface = LocalVolSurface([.2, .5], Grid1D.uniform(-.3, .3, 3),
                              [[.25, .20, .19], [.27, .23, .21]])
    t = .25
    f = market.at(t)
    ref = LocalVolPdePricer()
    baseline = ref.price_vanilla(surface, t, f.pure_forward, 100 - f.floor, "C", f.discount)[0]
    calls = []
    original = LocalVolPdePricer.price_chain

    def counted(self: LocalVolPdePricer, *args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LocalVolPdePricer, "price_chain", counted)
    rows = AmericanLocalVolPricer(401, 256).price_slice(
        market, surface, t, [100., 95.], ["C", "P"], quote_ids=["first", "second"]
    )
    assert calls == [1] and [row.quote_id for row in rows] == ["first", "second"]
    assert abs(rows[0].european - baseline) < .005
    assert abs(rows[0].raw_european - baseline) < .02


def test_expiry_and_dividend_round_to_same_date() -> None:
    """Different arithmetic for an expiry and its distribution gives one event."""
    curve = RateCurve((1.,), (0.,))
    market = AmericanMarket(100., curve, curve, 1., (Dividend(.1 + .2, 5.),))
    engine = AmericanLocalVolPricer()
    rounded = engine.price(market, _flat(), .3, 85., "C", exercise=Exercise.SPECIFIED,
                           exercise_times=(.3,), diagnostics=True)
    assert rounded.expiry_ex_dividend
    assert sum(step.pre_dividend for step in rounded.steps) == 1
    assert rounded.premium > 4.
    earlier = engine.price(market, _flat(), .3 - 1e-8, 85., "C")
    assert not earlier.expiry_ex_dividend


def test_terminal_event_and_degenerate_strike() -> None:
    engine = AmericanLocalVolPricer(101, 32)
    market = _market(cash=5.)
    result = engine.price(market, _flat(), .5, 85., "C", exercise=Exercise.SPECIFIED,
                          exercise_times=(.5,), diagnostics=True)
    assert sum(step.pre_dividend for step in result.steps) == 1
    assert result.premium > 4.0
    assert result.expiry_ex_dividend
    before, after = market.at(.5, left=True), market.at(.5)
    assert before.forward - after.forward == pytest.approx(5., abs=1e-12)
    assert before.floor == pytest.approx(5., abs=1e-12) and after.floor == 0.
    tiny = engine.price(market, _flat(), .25, 1., "C")
    assert not tiny.iv_defined
    state = market.at(.25)
    assert tiny.european == pytest.approx(state.discount * (state.forward - 1))
    call, put = engine.price_slice(market, _flat(), .25, [100., 100.], ["C", "P"])
    assert call.european - put.european == pytest.approx(
        state.discount * (state.forward - 100.), abs=1e-10,
    )
    at_zero = engine.price(market, _flat(), 0., 105., "P")
    assert at_zero.american == at_zero.european == 5 and not at_zero.iv_defined


def test_limits_rates_and_dates() -> None:
    engine = AmericanLocalVolPricer(151, 128)
    surface = _flat()
    assert engine.price(_market(.01, .1), surface, 1., 90., "C").premium > .1
    assert engine.price(_market(-.04), surface, 1., 90., "C").premium > .1
    short = engine.price(_market(), surface, .01, 150., "P")
    assert abs(short.american - 50) < .01
    knots = RateCurve((.1, .2, 1.), (.01, .02, .03))
    m = AmericanMarket(100., knots, knots, 1., (Dividend(.1 + .2, 3.),))
    res = engine.price(m, surface, .6, 100., "C", exercise=Exercise.SPECIFIED,
                       exercise_times=(.3,), diagnostics=True)
    assert sum(step.pre_dividend for step in res.steps) == 1
    assert res.premium > 0
    assert all(any(step.time == t for step in res.steps) for t in (.1, .2))


def test_invalid_inputs_and_solver_failure() -> None:
    m, s = _market(), _flat()
    p = AmericanLocalVolPricer()
    for args in [(1., 1., "IC"), (-1., 10., "P"), (1., 0., "C"), (2., 90., "P")]:
        with pytest.raises(ValueError):
            p.price(m, s, *args)
    with pytest.raises(ValueError):
        p.price(m, s, 1., 100., "C", exercise="unknown")
    with pytest.raises(ValueError):
        p.price(m, s, 1., 100., "C", exercise=Exercise.SPECIFIED, exercise_times=(2.,))
    with pytest.raises(ValueError):
        p.price_slice(m, s, 1., [80., 90.], ["P"])
    with pytest.raises(PricingError, match="failure-id") as caught:
        AmericanLocalVolPricer(max_iterations=1).price(m, s, 1., 100., "P", quote_id="failure-id")
    assert caught.value.__cause__.iterations == 1


def test_api_local_vol_payoff_codes() -> None:
    """Native C/P enums work before NumPy chooses the option array's string width."""
    pricer = AmericanLocalVolPricer()
    args = _market(), _flat(), .25
    put = pricer.price(*args, 100., 'P')
    call = pricer.price(*args, 105., 'C')
    assert pricer.price(*args, 100., OptionType.PUT) == put
    for codes in ([OptionType.PUT, 'C'], np.array(['P', 'C']),
                  np.array([OptionType.PUT, OptionType.CALL], dtype=object)):
        assert pricer.price_slice(*args, [100., 105.], codes) == (put, call)
    for code in (OptionType.INVERSE_CALL, OptionType.INVERSE_PUT, 'CALL', 'O'):
        with pytest.raises(ValueError):
            pricer.price(*args, 100., code)


@pytest.mark.parametrize("times", [(.5, 1.), (0., .5, 1.)])
def test_api_flat_reference_uses_only_active_rows(times: tuple[float, ...]) -> None:
    """After-expiry and zero-duration rows cannot switch the European price method."""
    from scipy.special import ndtr

    market = _market()
    engine = AmericanLocalVolPricer()
    base = engine.price(market, _flat(), .5, 100., "P")
    grid = _flat().grid
    vols = [[.2] * 3 if t == .5 else [.4] * 3 for t in times]
    surface = LocalVolSurface(times, grid, vols)
    actual = engine.price(market, surface, .5, 100., "P")
    d1 = (.05 + .5 * .2 ** 2) * np.sqrt(.5) / .2
    d2 = d1 - .2 * np.sqrt(.5)
    expected = 100. * (np.exp(-.05 * .5) * ndtr(-d2) - ndtr(-d1))
    assert abs(actual.european - expected) < 1e-10
    assert actual == base
    later = engine.price(market, surface, .75, 100., "P")
    assert later.european > engine.price(market, _flat(), .75, 100., "P").european


def test_api_expiry_and_volatility_knot_round_together() -> None:
    """Snapping to a dividend must not activate the next volatility bucket."""
    event = .1 + .2
    curve = RateCurve((1.,), (.03,))
    market = AmericanMarket(100., curve, curve, 1., (Dividend(event, 5.),))
    engine = AmericanLocalVolPricer()
    base = engine.price(market, _flat(), event, 100., "C")
    surface = LocalVolSurface([.3, 1.], _flat().grid, [[.2] * 3, [.4] * 3])
    assert engine.price(market, surface, .3, 100., "C") == base
