"""Provisional value-obstacle splitting for two-dimensional backward evolution.

Use Hundsdorfer-Verwer with the Ikonen-Toivanen source and projection, following
Haentjens and in 't Hout (2015), equation (4.4), arXiv:1309.0110. The tensor axes
and generator belong to the caller. All arrays are in the same valuation units.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from stochvolmodels.pde_solvers.adi import ADIConfig, ADIScheme, adi_step
from stochvolmodels.pde_solvers.operators_1d import PDEDirection
from stochvolmodels.pde_solvers.operators_2d import SplitOperator2D

OBSTACLE_ADI = ADIConfig(theta=.5 + np.sqrt(3.) / 6., scheme=ADIScheme.HUNDSDORFER_VERWER)


@dataclass(frozen=True, slots=True)
class ObstacleStep2D:
    """Projected state, source for the next interval and absolute supremum errors.

    Negative slack and negative multiplier measure feasibility separately.
    Complementarity uses min(U - g, h lambda) in value units. The backward Euler
    residual includes time and splitting errors. It is absent at a pure projection.
    """

    values: np.ndarray
    multiplier: np.ndarray
    active: NDArray[np.bool_]
    negative_slack: float
    negative_multiplier: float
    complementarity: float
    continuation_error: float
    implicit_residual: float | None


def _tensor(values: ArrayLike, shape: tuple[int, int]) -> np.ndarray:
    """Disallow accidental broadcasting and non-finite states."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 2 or not a.size or a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected a finite nonempty tensor of shape {shape}")
    return a


def project_obstacle(values: ArrayLike, obstacle: ArrayLike) -> ObstacleStep2D:
    """Project at an instantaneous event and clear the entire previous source.

    Parameters
    ----------
    values, obstacle : array_like
        Continuation and event floor on the same tensor nodes.
    """
    u = _tensor(values, np.shape(values))
    g = _tensor(obstacle, u.shape)
    return ObstacleStep2D(np.maximum(u, g), np.zeros_like(u), g > u, 0., 0., 0., 0., None)


def _forced_step(
    op: SplitOperator2D, u: np.ndarray, h: float, source: np.ndarray,
) -> np.ndarray:
    """Freeze the source in the predictor. It cancels in the HV correction."""
    direction = PDEDirection.BACKWARD
    theta = OBSTACLE_ADI.theta

    def sweep(rhs: np.ndarray, previous: np.ndarray) -> np.ndarray:
        """Apply the existing implicit directional solves in x then y."""
        x = op.solve_a1(rhs - theta * h * op.apply_a1(previous, direction), direction, h, theta)
        return op.solve_a2(x - theta * h * op.apply_a2(previous, direction), direction, h, theta)

    predictor = u + h * (op.apply_full(u, direction) + source)
    first = sweep(predictor, u)
    corrected = predictor + .5 * h * op.apply_full(first - u, direction)
    return sweep(corrected, first)


def adi_obstacle_step(
    operator: SplitOperator2D, values: ArrayLike, obstacle: ArrayLike, step_size: float,
    *, multiplier: ArrayLike | None = None,
) -> ObstacleStep2D:
    """Advance backward with the new-time obstacle and the previous multiplier.

    Parameters
    ----------
    operator : SplitOperator2D
        Generator on the interval, with natural endpoint rows.
    values, obstacle : array_like
        Later-time values and earlier-time lower bound in (x, y) order.
    step_size : float
        Positive elapsed time.
    multiplier : array_like, optional
        Previous nonnegative source in value per time unit. Defaults to zero.

    Returns
    -------
    ObstacleStep2D
        Updated values and multiplier, binding mask and step diagnostics.
    """
    h = float(step_size)
    if not 0. < h < np.inf:
        raise ValueError("step_size must be finite and positive")
    u = _tensor(values, operator.grid.shape)
    g = _tensor(obstacle, u.shape)
    old = np.zeros_like(u) if multiplier is None else _tensor(multiplier, u.shape)
    if np.any(old < 0.):
        raise ValueError("multiplier must be nonnegative")
    direction = PDEDirection.BACKWARD
    if np.any(old):
        bar = _forced_step(operator, u, h, old)
    else:
        bar = adi_step(operator, u, direction, h, OBSTACLE_ADI)
    free = bar - h * old
    projected = np.maximum(g, free)
    source = np.maximum(0., (g - free) / h)
    gap = projected - g
    active = source > 0.
    slack = projected - u - h * operator.apply_full(projected, direction)
    if not np.isfinite(slack).all() or not np.isfinite(source).all():
        raise FloatingPointError("non-finite obstacle update")
    return ObstacleStep2D(
        projected, source, active, max(0., -float(gap.min())), max(0., -float(source.min())),
        float(np.max(np.abs(np.minimum(gap, h * source)))),
        float(np.max(np.abs(slack), where=~active, initial=0.)),
        float(np.max(np.abs(np.minimum(gap, slack)))),
    )
