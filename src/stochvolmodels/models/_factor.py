"""Local rates for the one-factor backward equation under the money-market measure.

Write X for the log forward return and Y for the family's grid coordinate.
At each node, (b, A, C, V) gives the drift of Y and the instantaneous rates
of Var(dY), Cov(dX, dY) and Var(dX), in that order. For the transform
E[exp(-phi X)] the first derivative has coefficient b - phi C. Keep the
sign of C even where the asset loading can be negative.

Time is in years. Heston uses the variance level. Other grids start at
zero displacement in volatility, log volatility or log variance. Boundary
specifies how the finite grid ends are treated. Pricing validation and
stationary moment checks are separate operations on a FactorSpec.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Generic, NamedTuple, TypeVar

import numpy as np
from scipy.integrate import quad_vec

P = TypeVar("P")


class Coordinate(str, Enum):
    """State variable. Only variance is absolute, the others are initial increments."""

    VARIANCE = "variance"
    SIGNED_VOLATILITY = "signed_volatility_increment"
    LOG_VOLATILITY = "log_volatility_increment"
    LOG_VARIANCE = "log_variance_increment"


class Boundary(str, Enum):
    """Treatment of the two ends of the truncated interval."""

    HESTON = "retain_zero_and_continue_linearly"
    NEUMANN = "zero_slope"
    LOG_LEVEL = "extrapolate_level_and_reciprocal"


class FactorCoefficients(NamedTuple):
    """Rates of factor drift, factor variance, signed return covariance and return variance."""

    drift: np.ndarray
    variance: np.ndarray
    covariance: np.ndarray
    return_variance: np.ndarray


class VarianceMoments(NamedTuple):
    """First and second raw moments of stationary instantaneous variance."""

    mean: float
    second: float


@dataclass(frozen=True)
class FactorSpec(Generic[P]):
    """Family operations for a time-homogeneous money-market generator.

    Validate the parameters once before evaluating coefficients at state nodes.
    Deterministic variance is the time integral at each maturity. Stationary
    moments are a separate request and can be infinite for admissible prices.
    """

    coordinate: Coordinate
    boundary: Boundary
    initial_state: Callable[[P], float]
    validate: Callable[[P], None]
    factor_coefficients: Callable[[P, np.ndarray], FactorCoefficients]
    suggest_width: Callable[[P], float]
    deterministic_variance: Callable[[P, np.ndarray], np.ndarray | None]
    stationary_moments: Callable[[P], VarianceMoments]


def origin(params: object) -> float:
    """Initial coordinate for a displacement grid.

    Parameters
    ----------
    params : object
        Family parameters, unused because the displacement is relative to time zero.

    Returns
    -------
    float
        Zero for every centred coordinate.
    """
    return 0.0


def finite(**fields: float) -> None:
    """Check scalar model inputs before applying domain restrictions.

    Parameters
    ----------
    **fields : float
        Named finite real values. Booleans are rejected.

    Raises
    ------
    ValueError
        If a named input violates its domain.
    """
    for name, value in fields.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)):
            raise ValueError(f"{name} must be a finite real scalar, got {value!r}")


def positive(**fields: float) -> None:
    """Require strictly positive levels or rates.

    Parameters
    ----------
    **fields : float
        Named finite real values strictly above zero.

    Raises
    ------
    ValueError
        If a named input violates its domain.
    """
    finite(**fields)
    for name, value in fields.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value!r}")


def validate_noise(rho: float, volvol: float) -> None:
    """Check return dependence and diffusion magnitude.

    Parameters
    ----------
    rho : float
        Brownian correlation in [-1, 1].
    volvol : float
        Nonnegative diffusion loading, including the deterministic limit.

    Raises
    ------
    ValueError
        If a named input violates its domain.
    """
    finite(rho=rho, volvol=volvol)
    if abs(rho) > 1 or volvol < 0:
        raise ValueError(f"require |rho| <= 1 and volvol >= 0, got {rho=}, {volvol=}")


def integrate_variance(
    times: np.ndarray, variance: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Integrate a deterministic variance curve from zero to each maturity.

    Parameters
    ----------
    times : np.ndarray
        Nonnegative maturities in years.
    variance : callable
        Maps a vector of times to annualised instantaneous variances.

    Returns
    -------
    np.ndarray
        Cumulative variance in squared log-return units, in input order.

    Raises
    ------
    FloatingPointError
        If quadrature fails or produces a nonfinite integral.
    """
    value, _, info = quad_vec(
        lambda u: variance(times * u), 0.0, 1.0, epsabs=1e-14, epsrel=1e-12, full_output=True
    )
    if not info.success or not np.isfinite(value).all():
        raise FloatingPointError(f"integrated variance failed at times={times!r}: {info.message}")
    return times * value
