"""Provisional American LSV pricing, calendar, degeneracy and European duality."""

from dataclasses import replace

import numpy as np
import pytest

from stochvolmodels.data.american import AmericanMarket, Dividend, RateCurve
from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.lsv import FixedLogForwardJump, LeverageSurface, LSVModel
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D, PDEDirection
from stochvolmodels.pricers.american_local_vol import AmericanLocalVolPricer, Exercise
from stochvolmodels.pricers.american_lsv import AmericanLSVPricer, _operator
from stochvolmodels.pricers.logsv_pde_pricer import LogSvPdePricer
from stochvolmodels.utils.config import OptionType


def _market(cash: float = 0.) -> AmericanMarket:
    """One-year market at five percent funding, with optional cash at six months."""
    return AmericanMarket(
        100., RateCurve((1.,), (.05,)), RateCurve((1.,), (0.,)), 1.,
        (Dividend(.5, cash),) if cash else (),
    )


def _model(beta: float = -.35, volvol: float = .45) -> LSVModel:
    """Unit-leverage model with two independent Brownian inputs."""
    return LSVModel.from_params(LogSvParams(
        sigma0=.2, theta=.2, kappa1=2., kappa2=2., beta=beta, volvol=volvol,
    ))


def _limit() -> LSVModel:
    """Non-unit leverage and backbone with exactly 20% initial return diffusion."""
    leverage = LeverageSurface([1.], Grid1D.uniform(-1., 1., 3), [[1.25] * 3])
    return replace(_model(0., 0.), leverage_surface=leverage,
                   backbone_times=(1.,), backbone_scales=(.8,))


@pytest.mark.parametrize("beta", [-.35, .35])
def test_axes_drift_and_mixed_sign(beta: float) -> None:
    model = replace(_model(beta), backbone_times=(1.,), backbone_scales=(1.1,))
    grid = AmericanLSVPricer(31, 15).grid(model, .5)
    assert grid.shape == (31, 15) and grid.x.nodes[15] == 0.
    assert grid.y.nodes[0] == 0. and .2 in grid.y.nodes
    op = _operator(model, grid, .2)
    s = grid.y_mesh
    c = op.coefficients
    np.testing.assert_allclose(c.drift_y[:, 0], .4, rtol=0., atol=1e-14)
    np.testing.assert_allclose(c.drift_x, -.5 * (1.1 * s)**2, atol=1e-14, rtol=0.)
    np.testing.assert_allclose(c.variance_y, .5 * (beta**2 + .45**2) * s**2,
                               atol=1e-14, rtol=0.)
    actual = op.apply_a0(grid.x_mesh * s, PDEDirection.BACKWARD)
    np.testing.assert_allclose(actual[1:-1, 1:-1], (1.1 * beta * s**2)[1:-1, 1:-1],
                               atol=2e-13, rtol=0.)
    drift = op.apply_a2(s, PDEDirection.BACKWARD)
    np.testing.assert_allclose(drift[:, 0], .4, atol=1e-12, rtol=0.)


def test_scope_and_full_mma_check() -> None:
    engine, market = AmericanLSVPricer(21, 11), _market()
    with pytest.raises(ValueError, match="H=0.5"):
        LSVModel.from_params(LogSvParams(H=.2))
    with pytest.raises(ValueError, match="jump"):
        engine.price(market, replace(_model(), jump=FixedLogForwardJump(.2, -.1)), 1., 100., "P")
    surface = LeverageSurface([.3, .7, 1.], Grid1D.uniform(-1., 1., 3),
                              [[1.] * 3, [1., 1., 2.], [1.] * 3])
    invalid = replace(_model(.8), leverage_surface=surface,
                      backbone_times=(.4, .5, 1.), backbone_scales=(1., 1.5, 1.))
    with pytest.raises(ValueError, match="kappa2"):
        engine.price(market, invalid, 1., 100., "P")
    for t, k, side in [(-.1, 100., 'P'), (1.1, 100., 'P'), (1., 0., 'P'), (1., 100., 'IC')]:
        with pytest.raises(ValueError):
            engine.price(market, _model(), t, k, side)
    with pytest.raises(ValueError):
        engine.price(market, _model(), 1., 100., 'P', exercise=Exercise.SPECIFIED)
    at_zero = engine.price(market, _model(), 0., 105., 'P')
    assert at_zero.american == at_zero.european == 5. and not at_zero.iv_defined


def test_events_coordinates_and_reset() -> None:
    market = replace(_market(5.), rates=RateCurve((.15, 1.), (.03, .05)),
                     dividends=(Dividend(.25, 1.), Dividend(.5, 5.), Dividend(.7, 2.)))
    model = replace(_model(), backbone_times=(.2, 1.), backbone_scales=(1.1, .9),
                    leverage_surface=LeverageSurface(
                        [.3, 1.], Grid1D.uniform(-1, 1, 3), [[1.] * 3, [1.1] * 3]))
    engine = AmericanLSVPricer(31, 15)
    p = engine.price(market, model, .5, 100., 'C', diagnostics=True, quote_id='cash')
    assert p.quote_id == "cash" and p.expiry_ex_dividend and p.iv_defined
    assert [s.time for s in p.steps if s.pre_dividend] == [.5, .25]
    assert all(s.max_multiplier == 0. for s in p.steps if s.pre_dividend)
    assert all(s.active.shape == p.grid.shape for s in p.steps)
    assert {0., .15, .2, .25, .3, .5}.issubset({s.time for s in p.steps})
    assert len([s for s in p.steps if not s.pre_dividend]) >= 64
    assert max(max(s.negative_slack, s.negative_multiplier, s.complementarity)
               for s in p.steps) / 100 <= 1e-10
    assert any(s.implicit_residual is not None and s.implicit_residual > 0. for s in p.steps)
    print("diagnostics", max(s.negative_slack for s in p.steps),
          max(s.negative_multiplier for s in p.steps), max(s.complementarity for s in p.steps),
          max(s.implicit_residual or 0. for s in p.steps))
    assert p.premium == p.raw_american - p.raw_european
    assert p.american == max(p.european + p.premium, 0.) and p.premium > 0.
    state = market.at(.5)
    h = state.pure_forward
    shifted = OptionChain(
        ttms=np.array([.5]), forwards=np.array([h]), strikes_ttms=[np.array([100.-state.floor])],
        optiontypes_ttms=[np.array(['C'])], ids=None, discfactors=np.array([state.discount]),
    )
    ref = LogSvPdePricer(grid=p.grid, steps_per_interval=128).price_chain(shifted, model)
    assert abs(p.european - ref[0][0]) <= .02


def test_settlement_at_expiry_and_undefined_iv() -> None:
    market = replace(_market(5.), dividends=(Dividend(.5, 5.), Dividend(.8, 3.)))
    engine, model = AmericanLSVPricer(21, 11), _limit()
    state = market.at(.5)
    early = engine.price(market, model, .5, 1., 'C', exercise=Exercise.SPECIFIED,
                         exercise_times=(.5,), diagnostics=True)
    assert not early.iv_defined and early.expiry_ex_dividend
    assert early.european == pytest.approx(state.discount * (state.forward - 1.))
    assert early.premium == pytest.approx(5. * state.discount, abs=1e-8)
    assert sum(s.pre_dividend for s in early.steps) == 1
    eu = engine.price(market, model, .5, 1., 'P', exercise=Exercise.EUROPEAN)
    assert eu.premium == eu.european == eu.american == 0. and not eu.iv_defined


def test_immediate_floor_and_quote_order() -> None:
    engine = AmericanLSVPricer(31, 15)
    put, call = engine.price_slice(
        _market(), _model(), .25, [140., 100.], ["P", "C"], quote_ids=["deep", "atm"],
    )
    assert (put.quote_id, call.quote_id) == ("deep", "atm")
    assert put.american == max(40., put.european + put.premium)
    assert put.premium == put.raw_american - put.raw_european
    assert put.floor_adjustment >= 0. and call.floor_adjustment == 0.
    assert put.grid is None and not put.steps


@pytest.mark.slow
@pytest.mark.parametrize("side,cash", [('P', 0.), ('C', 5.)])
def test_constant_volatility_limit(side: str, cash: float) -> None:
    market = _market(cash)
    local = LocalVolSurface([1.], Grid1D.uniform(-1., 1., 3), [[.2] * 3])
    expected = AmericanLocalVolPricer().price(market, local, 1., 100., side)
    result = AmericanLSVPricer(201, 81, 128).price(market, _limit(), 1., 100., side)
    print("limit", side, expected.american, result.american, result.european, result.premium)
    assert abs(result.american - expected.american) <= .01
    assert abs(result.european - expected.european) <= .01
    assert abs(result.premium - expected.premium) <= .01


@pytest.mark.slow
@pytest.mark.parametrize("beta", [-.35, .35])
def test_backward_against_forward_density(beta: float) -> None:
    """Use a separate forward Douglas integration at twice the time resolution."""
    market, model = _market(), _model(beta)
    engine = AmericanLSVPricer(201, 81, 128)
    strikes, sides = np.array([90., 100., 110.]), np.array(['P', 'P', 'C'])
    backward = engine.price_slice(market, model, 1., strikes, sides, exercise=Exercise.EUROPEAN)
    state = market.at(1.)
    chain = OptionChain(
        ttms=np.array([1.]), forwards=np.array([state.forward]), strikes_ttms=[strikes],
        optiontypes_ttms=[sides], ids=None, discfactors=np.array([state.discount]),
    )
    reference = LogSvPdePricer(
        grid=engine.grid(model, 1.), steps_per_interval=256, quadratic_start=False,
    ).price_chain(chain, model)[0]
    for k, price, other in zip(strikes, backward, reference, strict=True):
        print("European", beta, k, price.raw_european, price.european, other)
        assert price.premium == 0. and price.american == price.european
        assert abs(price.raw_european - other) <= .02
        assert abs(price.raw_european - price.european) <= .02


def test_api_lsv_payoff_codes_and_horizon() -> None:
    """Enum and string calls agree on an expiry rounded across a terminal payment."""
    market = replace(_market(), horizon=.3, dividends=(Dividend(.3, 5.),))
    pricer, model = AmericanLSVPricer(31, 15), _model()
    expected = pricer.price_slice(market, model, .3, [100., 105.], ['P', 'C'])
    assert all(p.expiry_ex_dividend for p in expected)
    args = market, model, .1 + .2
    assert pricer.price(*args, 100., OptionType.PUT) == expected[0]
    codes = np.array([OptionType.PUT, OptionType.CALL], dtype=object)
    assert pricer.price_slice(*args, [100., 105.], codes) == expected
    for code in (OptionType.INVERSE_CALL, OptionType.INVERSE_PUT, 'PUT', 'O'):
        with pytest.raises(ValueError):
            pricer.price(*args, 100., code)
