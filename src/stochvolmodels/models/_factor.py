"""Local coefficients and grid conventions shared by the one-factor families."""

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
    """Return the initial value of a centred coordinate."""
    return 0.0


def finite(**fields: float) -> None:
    """Check scalar model inputs before applying domain restrictions."""
    for name, value in fields.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)):
            raise ValueError(f"{name} must be a finite real scalar, got {value!r}")


def positive(**fields: float) -> None:
    """Require strictly positive finite levels or rates."""
    finite(**fields)
    for name, value in fields.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value!r}")


def validate_noise(rho: float, volvol: float) -> None:
    """Validate a Brownian correlation and a total diffusion loading."""
    finite(rho=rho, volvol=volvol)
    if abs(rho) > 1 or volvol < 0:
        raise ValueError(f"require |rho| <= 1 and volvol >= 0, got {rho=}, {volvol=}")


def integrate_variance(
    times: np.ndarray, variance: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Integrate a deterministic instantaneous variance curve for each maturity in years."""
    value, _, info = quad_vec(
        lambda u: variance(times * u), 0.0, 1.0, epsabs=1e-14, epsrel=1e-12, full_output=True
    )
    if not info.success or not np.isfinite(value).all():
        raise FloatingPointError(f"integrated variance failed at times={times!r}: {info.message}")
    return times * value
