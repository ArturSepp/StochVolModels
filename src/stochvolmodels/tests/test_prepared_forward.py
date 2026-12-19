"""Static forward factor reuse against uncached theta propagation on the identical grid."""

import numpy as np

from stochvolmodels.pde_solvers import (
    BoundaryPair1D,
    Grid1D,
    PDE1DCoefficients,
    PDE1DSolver,
    PDEDirection,
    StaticCoefficientProvider1D,
    TimeStepConfig,
)
from stochvolmodels.pde_solvers._prepared_forward import PreparedForwardSteps


def test_prepared_forward_across_projections_and_varying_exact_steps():
    grid = Grid1D.uniform(-1.0, 1.0, 91)
    coeff = StaticCoefficientProvider1D(PDE1DCoefficients.constant(grid.size, 0.03, -0.035, 0.0))
    boundary = BoundaryPair1D.natural()
    prepared = PreparedForwardSteps(grid, coeff, boundary)
    ref = grid.project_delta(0.0)
    actual = ref.copy()
    for theta, times in (
        (1.0, [0.0, 0.001, 0.002]),
        (0.5, [0.002, 0.003, 0.005]),
        (1.0, [0.005, 0.006, 0.007]),
    ):
        baseline = PDE1DSolver(TimeStepConfig(theta=theta)).solve(
            grid, coeff, boundary, PDEDirection.FORWARD, times, ref
        )
        negative = prepared.advance(times, theta, actual)
        np.testing.assert_allclose(
            negative, max(d.negative_mass for d in baseline.diagnostics), atol=1e-15
        )
        np.testing.assert_allclose(actual, baseline.values, atol=2e-14, rtol=2e-14)
        kept = np.clip((0.03 - grid.cell_edges[:-1]) / np.diff(grid.cell_edges), 0.0, 1.0)
        ref = baseline.values * kept
        actual *= kept
    assert len(prepared.factors) == len(
        set(
            (th, b - a)
            for th, ms in (
                (1.0, [0.0, 0.001, 0.002]),
                (0.5, [0.002, 0.003, 0.005]),
                (1.0, [0.005, 0.006, 0.007]),
            )
            for a, b in zip(ms, ms[1:])
        )
    )


def test_prepared_static_quanto_matches_generic_contract_law():
    from stochvolmodels.pricers.accumulator import _surviving_law
    from stochvolmodels.products.accumulator import AccumulatorDirection, AccumulatorState
    from stochvolmodels.tests.test_accumulator_pde import contract, flat_market

    model = flat_market(-0.02, foreign=True)
    terms = contract(AccumulatorDirection.DECUMULATOR, count=37, monthly=True)
    state = AccumulatorState.at_issue(terms, model.asof)
    discounts = np.exp(-0.03 * terms.payment_times)
    args = (terms, state, model, discounts, 401, 1.2, 4)
    generic, *reference = _surviving_law(*args, prepare=False)
    prepared, *diagnostics = _surviving_law(*args, prepare=True)
    for strike in (0.92, 1.0, 1.08):
        np.testing.assert_allclose(prepared(strike), generic(strike), rtol=1e-12, atol=1e-12)
    for actual, expected in zip(diagnostics, reference, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_time_dependent_surface_uses_generic_steps(monkeypatch):
    from dataclasses import replace
    from stochvolmodels.models.lsv.local_vol import LocalVolSurface
    from stochvolmodels.pricers import accumulator
    from stochvolmodels.products.accumulator import AccumulatorDirection, AccumulatorState
    from stochvolmodels.tests.test_accumulator_pde import contract, flat_market

    def reject_static_factorization(*args, **kwargs):
        raise AssertionError("A time-dependent generator entered the static prepared path")

    monkeypatch.setattr(accumulator, "PreparedForwardSteps", reject_static_factorization)
    model = flat_market(0.03)
    surface = LocalVolSurface(
        np.array([0.03, 0.5]),
        model.surfaces[0].grid,
        np.array([[0.24, 0.20, 0.19], [0.31, 0.23, 0.20]]),
    )
    model = replace(model, surfaces=(surface,))
    terms = contract(AccumulatorDirection.ACCUMULATOR, count=37, monthly=True)
    args = (
        terms,
        AccumulatorState.at_issue(terms, model.asof),
        model,
        np.exp(-0.03 * terms.payment_times),
        401,
        1.2,
        4,
    )
    actual = accumulator._surviving_law(*args, prepare=True)[0](0.98)
    reference = accumulator._surviving_law(*args, prepare=False)[0](0.98)
    np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=0)
