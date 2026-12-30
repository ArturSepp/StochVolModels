"""Cross-check a tridiagonal obstacle step by exhaustive active-set enumeration."""

from itertools import product

import numpy as np
import pytest

from stochvolmodels.pde_solvers import BoundaryPair1D
from stochvolmodels.pde_solvers.obstacle_1d import ObstacleError, solve_obstacle
from stochvolmodels.pde_solvers.solver_1d import _solve_backward_system
from stochvolmodels.pde_solvers.tridiagonal import TridiagonalOperator


def _matrix() -> TridiagonalOperator:
    return TridiagonalOperator([-1.] * 4, [3.] * 5, [-1.] * 4)


@pytest.mark.parametrize("floor", [[-1.] * 5, [3., 0., 4., 0., 3.], [1., 2., 3., 4., 5.]])
def test_exhaustive_policy(floor: list[float]) -> None:
    matrix = _matrix()
    rhs = np.array([0., 1., 2., 1., 0.])
    g = np.array(floor)
    dense = matrix.to_dense()
    candidates = []
    for policy in product([False, True], repeat=5):
        active = np.array(policy)
        trial = np.linalg.solve(
            np.where(active[:, None], np.eye(5), dense), np.where(active, g, rhs)
        )
        if np.all(trial >= g - 1e-12) and np.all(dense @ trial >= rhs - 1e-12):
            candidates.append(trial)
    assert candidates
    step = solve_obstacle(matrix, rhs, g, time=0.25)
    for exact in candidates:
        np.testing.assert_allclose(step.values, exact, atol=1e-12, rtol=0)
    assert max(step.residual, step.negative_slack, step.continuation_error) <= 1e-10
    assert np.max(np.abs(np.minimum(dense @ step.values - rhs, step.values - g))) <= 1e-10


def test_dirichlet_elimination_and_linear_limit() -> None:
    matrix = _matrix()
    rhs = np.arange(5.)
    bc = BoundaryPair1D.dirichlet(4., 0.25)
    ref = _solve_backward_system(matrix, rhs, bc)
    for floor in (None, np.zeros(5)):
        step = solve_obstacle(matrix, rhs, floor, time=0., boundaries=bc)
        np.testing.assert_allclose(step.values, ref, rtol=1e-13)
    np.testing.assert_array_equal(rhs, np.arange(5.))


def test_reject_bad_steps() -> None:
    with pytest.raises(ObstacleError, match="pivot"):
        solve_obstacle(TridiagonalOperator([0], [0., 1.], [0]), [1, 1], [1, 0], time=0.)
    with pytest.raises(ObstacleError, match="monoton"):
        solve_obstacle(TridiagonalOperator([1], [2., 2.], [0]), [1, 1], [1, 0], time=0.)
    with pytest.raises(ObstacleError, match="iteration") as caught:
        solve_obstacle(_matrix(), np.zeros(5), [3., 0., 4., 0., 3.], time=.3,
                       max_iterations=1)
    assert caught.value.time == .3
    assert caught.value.iterations == 1
    assert caught.value.residual > 0 and 0 <= caught.value.node < 5
    with pytest.raises(ValueError):
        solve_obstacle(_matrix(), np.full(5, np.nan), None, time=0.)
