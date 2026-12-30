"""Provisional tridiagonal backward steps with a lower value obstacle.

Use policy iteration (Reisinger and Witte, 2012, Algorithm 1) on the interior
after eliminating prescribed values. All terms have the caller's value units.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_banded

from .boundaries import BoundaryKind, BoundaryPair1D
from .tridiagonal import TridiagonalOperator


class ObstacleError(RuntimeError):
    """Failure of a line step, including the worst node and raw residual."""

    def __init__(
        self, reason: str, time: float, node: int, iterations: int = 0, residual: float = np.inf,
    ) -> None:
        """Attach numerical context even if a policy could never be solved."""
        self.time, self.node = time, node
        self.iterations, self.residual = iterations, residual
        super().__init__(f"{reason} at {time=}, {node=}, {iterations=}, {residual=}")


@dataclass(frozen=True, slots=True)
class ObstacleStep:
    """Solution, binding mask and unscaled infinity norms on unconstrained rows."""

    values: NDArray[np.float64]
    active: NDArray[np.bool_]
    iterations: int
    residual: float
    negative_slack: float
    continuation_error: float


def solve_obstacle(
    matrix: TridiagonalOperator,
    rhs: ArrayLike,
    obstacle: ArrayLike | None,
    *,
    time: float,
    boundaries: BoundaryPair1D | None = None,
    max_iterations: int = 1024,
) -> ObstacleStep:
    """Solve min(Mu - b, u - g) = 0 using tridiagonal policy iteration.

    Parameters
    ----------
    matrix : TridiagonalOperator
        Implicit line matrix. Require a strictly diagonally dominant M-matrix.
    rhs, obstacle : array_like
        Full right side b and floor g. With no floor solve one linear backward step.
    time : float
        Calendar time for error reporting.
    boundaries : BoundaryPair1D, optional
        Natural or prescribed endpoints. Prescribed values must respect the floor.
    max_iterations : int
        Maximum number of policy solves including the initial continuation policy.

    Returns
    -------
    ObstacleStep
        Full solution, active policy and raw errors. Ties use continuation.

    Raises
    ------
    ObstacleError
        On loss of monotonicity, a bad pivot, cycling or failure to converge.
    """
    if not isinstance(max_iterations, Integral) or max_iterations < 1 or not np.isfinite(time):
        raise ValueError("require a finite time and a positive iteration limit")
    n = matrix.size
    b = np.asarray(rhs, dtype=float)
    g = None if obstacle is None else np.asarray(obstacle, dtype=float)
    for vector in (b, g):
        if vector is not None and (vector.shape != (n,) or not np.isfinite(vector).all()):
            raise ValueError("each input vector must be finite and match the matrix size")
    bc = boundaries or BoundaryPair1D.natural()
    for condition in (bc.left, bc.right):
        if condition.kind not in (BoundaryKind.DIRICHLET, BoundaryKind.NATURAL):
            raise ValueError("only natural or Dirichlet boundaries are supported")
    first = int(bc.left.kind is BoundaryKind.DIRICHLET)
    stop = n - int(bc.right.kind is BoundaryKind.DIRICHLET)
    if stop <= first:
        raise ValueError("a line requires at least one free row")

    part = slice(first, stop)
    diag = matrix.diagonal[part]
    lower = matrix.lower[first:stop - 1]
    upper = matrix.upper[first:stop - 1]
    # Strict dominance gives a positive lower bound on every elimination
    # pivot, including after any subset of rows is replaced by identity.
    tolerance = 64 * np.finfo(float).eps * n * max(1., float(np.max(np.abs(diag))))
    if np.min(diag) <= tolerance:
        raise ObstacleError("invalid pivot", time, first + int(np.argmin(diag)))
    dominance = diag.copy()
    dominance[1:] -= np.abs(lower)
    dominance[:-1] -= np.abs(upper)
    if np.any(lower > 0) or np.any(upper > 0) or np.any(dominance <= tolerance):
        bad = dominance <= tolerance
        bad[1:] |= lower > 0
        bad[:-1] |= upper > 0
        raise ObstacleError("non-monotone or unsafe pivot", time, first + int(np.argmax(bad)))

    values = np.empty(n)
    target = b[part].copy()
    if first:
        values[0] = bc.left.value
        target[0] -= matrix.lower[0] * values[0]
    if stop < n:
        values[-1] = bc.right.value
        target[-1] -= matrix.upper[-1] * values[-1]
    if g is not None:
        for i in (0, n - 1):
            if (i < first or i >= stop) and values[i] < g[i]:
                raise ObstacleError("boundary below obstacle", time, i)
    active = np.zeros(n, dtype=bool)
    policy = active[part]
    seen = set()
    scale = max(float(np.max(np.abs(target))), np.finfo(float).tiny)
    if g is not None:
        scale = max(scale, float(np.max(np.abs(g))))
    for count in range(1, max_iterations + 1):
        try:
            # Use the same compiled tridiagonal solve for both members of a
            # pair. Rows follow solver_1d's endpoint elimination convention.
            bands = np.zeros((3, stop - first))
            bands[1], bands[0, 1:], bands[2, :-1] = diag, upper, lower
            line = target.copy()
            if g is not None:
                seen.add(policy.tobytes())
                bands[1, policy] = 1.
                bands[0, 1:][policy[:-1]] = 0.
                bands[2, :-1][policy[1:]] = 0.
                line[policy] = g[part][policy]
            values[part] = solve_banded(
                (1, 1), bands, line, overwrite_ab=True, overwrite_b=True, check_finite=False,
            )
        except np.linalg.LinAlgError as error:
            raise ObstacleError("failed pivot", time, first, count) from error
        if not np.isfinite(values).all():
            node = int(np.argmax(~np.isfinite(values)))
            raise ObstacleError("non-finite solution", time, node, count)

        continuation = (matrix.apply(values) - b)[part]
        slack = values[part] - g[part] if g is not None else np.full_like(target, np.inf)
        error = np.abs(np.minimum(continuation, slack))
        node = int(np.argmax(error))
        residual = float(error[node])
        policy[:] = slack < continuation
        if residual <= 1e-12 * scale:
            negative = float(max(0., -np.min(slack)))
            linear = float(np.max(np.abs(continuation[~policy]), initial=0.))
            values.setflags(write=False)
            active.setflags(write=False)
            return ObstacleStep(values, active, count, residual, negative, linear)
        if g is None or policy.tobytes() in seen:
            raise ObstacleError("stalled policy iteration", time, first + node, count, residual)
    raise ObstacleError("iteration limit", time, first + node, max_iterations, residual)
