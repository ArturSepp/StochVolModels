"""Exercise splitting against ordinary ADI and an independent dense forced solve."""

import numpy as np
import pytest

from stochvolmodels.pde_solvers import (
    ADIConfig, ADIScheme, BoundaryPair1D, BoundarySet2D, Grid1D, PDE2DCoefficients,
    PDEDirection, TensorGrid2D,
)
from stochvolmodels.pde_solvers.adi import adi_step
from stochvolmodels.pde_solvers.obstacle_2d import adi_obstacle_step, project_obstacle
from stochvolmodels.pde_solvers.operators_2d import SplitOperator2D


def _operator() -> SplitOperator2D:
    """Small asymmetric tensor with discount and a nonzero mixed term."""
    grid = TensorGrid2D(Grid1D([-.8, -.3, 0., .2, .7]), Grid1D([0., .15, .41, .8]))
    x, y = grid.x_mesh, grid.y_mesh
    coeff = PDE2DCoefficients(
        .04 + .03 * x**2, -.02 + .02 * x, .03 + .02 * y**2,
        .03 - .1 * y, .02 * np.cos(x + y), .025 + .01 * y,
    )
    b = BoundaryPair1D.natural()
    return SplitOperator2D.build(grid, coeff, BoundarySet2D(b, b))


def test_inactive_matches_ordinary_adi() -> None:
    op = _operator()
    v = 100. * np.exp(.1 * op.grid.x_mesh) + op.grid.y_mesh
    cfg = ADIConfig(theta=.5 + np.sqrt(3) / 6, scheme=ADIScheme.HUNDSDORFER_VERWER)
    expected = adi_step(op, v, PDEDirection.BACKWARD, .03, cfg)
    out = adi_obstacle_step(op, v, np.zeros_like(v), .03)
    np.testing.assert_allclose(out.values, expected, rtol=0., atol=1e-11 * 100.)
    assert not out.active.any() and not out.multiplier.any()
    print("inactive", np.max(np.abs(out.values - expected)))


def test_forced_predictor_against_dense_system() -> None:
    """Independently solve the two sweeps including the previous source."""
    op = _operator()
    x, y = op.grid.x_mesh, op.grid.y_mesh
    h = .07
    theta = .5 + np.sqrt(3) / 6
    v = 100. + np.cos(x + y)
    lam = 5. * (1. + x**2 + y)
    g = 100. + 2. * x
    eye = np.eye(x.size)
    mats = [np.column_stack([
        apply(col.reshape(x.shape), PDEDirection.BACKWARD).ravel() for col in eye
    ]) for apply in (op.apply_a0, op.apply_a1, op.apply_a2)]
    a = sum(mats)

    def sweep(rhs: np.ndarray, previous: np.ndarray) -> np.ndarray:
        for part in mats[1:]:
            b = h * theta * part
            rhs = np.linalg.solve(eye - b, rhs - b @ previous)
        return rhs

    u = v.ravel()
    initial = u + h * (a @ u + lam.ravel())
    first = sweep(initial, u)
    bar = sweep(initial + .5 * h * (a @ (first - u)), first).reshape(v.shape)
    out = adi_obstacle_step(op, v, g, h, multiplier=lam)
    correct = np.maximum(g, bar - h * lam)
    new_lam = np.maximum(0., lam + (g - bar) / h)
    np.testing.assert_allclose(out.values, correct, atol=1e-11, rtol=0.)
    np.testing.assert_allclose(out.multiplier, new_lam, atol=1e-10, rtol=0.)
    assert 0 < out.active.sum() < x.size
    slack = (eye - h * a) @ correct.ravel() - u
    residual = np.max(np.abs(np.minimum(slack, (correct - g).ravel())))
    print("forced", np.max(np.abs(out.values - correct)), np.max(np.abs(out.multiplier - new_lam)),
          out.negative_slack, out.negative_multiplier, out.complementarity, out.implicit_residual)
    assert residual > 1e-7
    assert out.implicit_residual == pytest.approx(residual, abs=1e-11)
    assert max(out.negative_slack, out.negative_multiplier, out.complementarity) / 100 <= 1e-10
    assert np.max(np.abs((out.values - g) * out.multiplier)) / 100**2 <= 1e-10


def test_changing_obstacle_and_restart() -> None:
    op = _operator()
    v = np.ones(op.grid.shape)
    first = adi_obstacle_step(op, v, 2. * v, .1)
    assert np.all(first.multiplier > 0)
    released = adi_obstacle_step(op, first.values, .1 * v, .1, multiplier=first.multiplier)
    assert not released.active.any()
    event = project_obstacle(first.values, np.where(op.grid.x_mesh < 0., 3., 1.))
    assert np.array_equal(event.active, op.grid.x_mesh < 0.)
    assert not event.multiplier.any()
    np.testing.assert_array_equal(event.values, np.where(op.grid.x_mesh < 0., 3., 2.))
    assert event.implicit_residual is None


def test_invalid_tensors_and_steps() -> None:
    op = _operator()
    v = np.ones(op.grid.shape)
    for h in [0., -.1, np.nan]:
        with pytest.raises(ValueError):
            adi_obstacle_step(op, v, v, h)
    for bad in [v.T, np.full_like(v, np.nan)]:
        with pytest.raises(ValueError):
            adi_obstacle_step(op, v, bad, .02)
        with pytest.raises(ValueError):
            project_obstacle(v, bad)
    with pytest.raises(ValueError):
        adi_obstacle_step(op, v, v, .02, multiplier=-v)
