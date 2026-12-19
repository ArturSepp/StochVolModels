"""Wheel-level compatibility, independent repricing and spot/vol bump checks."""

from dataclasses import replace
import numpy as np
import pytest
import vanilla_option_pricers as vop

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.tests.test_accumulator_pde import contract, flat_market
from stochvolmodels.tests.test_brc_pricer import note
from stochvolmodels.tests.test_correlated_local_vol import market
from stochvolmodels.tests.test_sparse_local_vol import chain
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.products.accumulator import AccumulatorDirection, AccumulatorState
from stochvolmodels.pricers.accumulator import quote_accumulator_strike, value_accumulator
from stochvolmodels.pricers.barrier_reverse_convertible import (
    BrcConfig,
    BrcRequest,
    quote_brc_coupon,
    value_brc,
)
from stochvolmodels.products.barrier_reverse_convertible import BrcState, TouchState


def test_sparse_fit_export_and_legacy_controls():
    from stochvolmodels.fitters import fit_sparse_local_vol, fit_sparse_local_vol_surface

    smile = chain([0.25, 0.235, 0.22, 0.212, 0.204])
    old = fit_sparse_local_vol(smile, spot=1.0)
    new = fit_sparse_local_vol_surface(smile)
    assert old.status == new.status == "ok"
    np.testing.assert_allclose(new.surface.values, old.surface.values, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(new.refined_iv_bp[0], old.refined_iv_bp, atol=1e-7)


def test_multirow_native_prices_against_piecewise_black():
    from stochvolmodels.fitters import fit_sparse_local_vol_surface
    from stochvolmodels.pricers.local_vol_pde_pricer import LocalVolPdePricer
    from stochvolmodels.pde_solvers import Grid1D

    times = np.array([0.25, 0.75])
    forwards = np.array([102.0, 107.0])
    dfs = np.array([0.99, 0.965])
    vols = np.sqrt(np.cumsum(np.diff(np.r_[0.0, times]) * np.square([0.21, 0.29])) / times)
    strikes = [
        f * k
        for f, k in zip(forwards, (np.array([0.92, 1.0, 1.07]), np.array([0.86, 0.96, 1.04, 1.13])))
    ]
    sides = [np.where(k < f, "P", "C") for k, f in zip(strikes, forwards)]
    iv = [np.full(len(k), sigma) for k, sigma in zip(strikes, vols)]
    values = OptionChain(
        ttms=times,
        forwards=forwards,
        discfactors=dfs,
        ids=np.array(["3M", "9M"]),
        strikes_ttms=strikes,
        optiontypes_ttms=sides,
        mid_ivs=iv,
    )
    fit = fit_sparse_local_vol_surface(values, grid_size=401)
    assert fit.status == "ok"
    # Price previously unused strikes on an independent mesh against exact Black integrals.
    probe = [np.array([0.94, 1.02, 1.09]) * f for f in forwards]
    kinds = [np.where(k < f, "P", "C") for k, f in zip(probe, forwards)]
    off = replace(values, strikes_ttms=probe, optiontypes_ttms=kinds, mid_ivs=None)
    prices = LocalVolPdePricer(grid=Grid1D.uniform(-2.0, 2.0, 1001)).price_chain(
        off, fit.surface, time_grid=np.unique(np.r_[np.arange(0.0, 0.75, 1 / 365), times])
    )
    for i, k in enumerate(probe):
        exact = vop.compute_bsm_vanilla_slice_prices(
            times[i], forwards[i], k, np.full(3, vols[i]), kinds[i], dfs[i]
        )
        np.testing.assert_allclose(prices[i], exact, atol=0.025, rtol=0)


def test_public_forward_and_preparation():
    from stochvolmodels.models.basket import extend_forward_curve
    from stochvolmodels.pde_solvers import PreparedForwardSteps
    from stochvolmodels.pde_solvers._prepared_forward import PreparedForwardSteps as legacy

    assert PreparedForwardSteps is legacy
    days = np.array([0.0, 30.0, 180.0])
    values = np.exp(np.outer(days, [0.0002, -0.0003])) * [100, 200]
    t, extended = extend_forward_curve(days, values, 373.0)
    np.testing.assert_array_equal(extended[:-1], values)
    np.testing.assert_allclose(extended[-1], np.exp(373 * np.array([0.0002, -0.0003])) * [100, 200])
    assert t[-1] == 373
    with pytest.raises(ValueError):
        extend_forward_curve([0, 0], [1, 2], 1)


@pytest.mark.parametrize("direction", list(AccumulatorDirection))
def test_signed_issue_target_and_density_delta(direction):
    from stochvolmodels.pricers.accumulator import accumulator_spot_delta

    m = flat_market(0.01)
    t = contract(direction, count=20, monthly=True)
    state = AccumulatorState.at_issue(t, m.asof)
    args = dict(discount_currency="USD", discount_factors=np.exp(-0.03 * t.payment_times))
    par = quote_accumulator_strike(t, m, **args)
    fee = quote_accumulator_strike(
        t, m, target_pv=-2.0, reference_strike_ratio=par.strike_ratio, **args
    )
    assert fee.status == "ok" and abs(fee.par_residual) < 1e-8
    assert abs(fee.reference_pv) < 0.005
    args["strike_ratio"] = fee.strike_ratio
    mark = value_accumulator(t, state, m, **args)
    assert mark.value == pytest.approx(-2.0, abs=0.003)
    delta = accumulator_spot_delta(t, state, m, **args)

    def bump(e):
        return value_accumulator(
            t, state, replace(m, forward_levels=m.forward_levels * (1 + e)), **args
        ).value

    for e in (2e-5, 1e-5):
        assert delta == pytest.approx(
            (bump(e) - bump(-e)) / (2 * e * m.spots[0]), rel=0.006, abs=0.002
        )


def test_basket_quote_and_paired_sensitivities():
    from stochvolmodels.pricers.brc_exposures import brc_exposures

    m = market()
    t = replace(note(m), asset_ids=("A",), fixings=[100.0], barriers=[70.0])
    state = BrcState(asof=m.asof, touch=TouchState.CLEAR)
    cfg = BrcConfig(
        mc=LSVMonteCarloConfig(paths=2048, steps_per_year=32, seed=37),
        max_refinement=0,
        keep_groups=True,
    )
    args = dict(discount_factor=0.96, discount_currency="USD", config=cfg)
    par = quote_brc_coupon(t, m, **args)
    fee = quote_brc_coupon(t, m, issuance_margin=0.02, **args)
    assert fee.coupon == pytest.approx(par.coupon - 0.02 / 0.96)
    assert value_brc(t, state, m, coupon=fee.coupon, **args).value == pytest.approx(98.0)
    req = BrcRequest(
        terms=t, state=state, coupon=fee.coupon, discount_factor=0.96, discount_currency="USD"
    )
    risk = brc_exposures([req], m, config=cfg)[0][0]
    for quantity, expected, e in (("spot", risk.spot_delta, 0.005), ("vol", risk.vega_1pct, 0.005)):
        vals = []
        for sign in (-1, 1):
            if quantity == "spot":
                curves = m.forward_levels.copy()
                curves[:, 0] *= 1 + sign * e
                bumped = replace(m, forward_levels=curves)
            else:
                surfaces = list(m.surfaces)
                s = surfaces[0]
                surfaces[0] = replace(s, values=s.values + sign * e)
                bumped = replace(m, surfaces=tuple(surfaces))
            vals.append(value_brc(t, state, bumped, coupon=fee.coupon, **args).value)
        scale = 1 / m.spots[0] if quantity == "spot" else 0.01
        assert expected == pytest.approx((vals[1] - vals[0]) * scale / (2 * e), abs=1e-10)
    assert risk.spot_delta_se == pytest.approx(
        np.std(risk.spot_groups, ddof=1) / np.sqrt(len(risk.spot_groups))
    )


def test_public_prepared_solver_validates_its_grid():
    from stochvolmodels.pde_solvers import (
        BoundaryPair1D,
        Grid1D,
        PDE1DCoefficients,
        PreparedForwardSteps,
        StaticCoefficientProvider1D,
    )

    grid = Grid1D.uniform(-1.0, 1.0, 51)
    provider = StaticCoefficientProvider1D(PDE1DCoefficients.constant(grid.size, 0.03, -0.035, 0.0))
    edges = BoundaryPair1D.natural()
    steps = PreparedForwardSteps(grid, provider, edges)
    with pytest.raises(ValueError, match="time-independent"):
        PreparedForwardSteps(grid, object(), edges)
    with pytest.raises(ValueError, match="vector"):
        steps.advance([0.0, 0.01], 0.5, np.zeros(grid.size + 1))
    with pytest.raises(ValueError, match="increasing"):
        steps.advance([0.01, 0.005], 0.5, np.zeros(grid.size))
