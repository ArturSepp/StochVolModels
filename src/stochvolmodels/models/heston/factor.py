"""Square-root variance with attainable zero and a linear upper boundary."""

from __future__ import annotations

import numpy as np

from stochvolmodels.models._factor import (
    Boundary,
    Coordinate,
    FactorCoefficients,
    FactorSpec,
    VarianceMoments,
    finite,
    integrate_variance,
    positive,
    validate_noise,
)
from .params import HestonParams


def validate(p: HestonParams) -> None:
    """Check the money-market pricing domain independently of grid resolution."""
    validate_noise(p.rho, p.volvol)
    positive(kappa=p.kappa, theta=p.theta)
    finite(v0=p.v0)
    if p.v0 < 0:
        raise ValueError(f"require nonnegative v0, got {p.v0!r}")


def suggest_width(p: HestonParams) -> float:
    """Return the prototype upper variance endpoint for validated inputs."""
    return max(5 * p.v0, 5 * p.theta + 8 * p.volvol**2 / p.kappa)


def factor_coefficients(p: HestonParams, y: np.ndarray) -> FactorCoefficients:
    """Evaluate the local rates in variance.

    Parameters
    ----------
    p : HestonParams
        Validated money-market parameters.
    y : np.ndarray
        Variance nodes including the attainable origin.

    Returns
    -------
    FactorCoefficients
        Drift, variance rate, signed covariance with log return and asset variance.
    """
    return FactorCoefficients(
        p.kappa * (p.theta - y), p.volvol**2 * y, p.rho * p.volvol * y, y
    )


def deterministic_variance(p: HestonParams, times: np.ndarray) -> np.ndarray | None:
    """Integrate the deterministic variance at each maturity, or return None for diffusion."""
    if p.volvol != 0:
        return None
    return integrate_variance(
        times, lambda t: p.theta + (p.v0 - p.theta) * np.exp(-p.kappa * t)
    )


def stationary_moments(p: HestonParams) -> VarianceMoments:
    """Return stationary E[V] and E[V²] under the money-market dynamics."""
    validate(p)
    return VarianceMoments(p.theta, p.theta * (p.theta + p.volvol**2 / (2 * p.kappa)))


SPEC: FactorSpec[HestonParams] = FactorSpec(
    coordinate=Coordinate.VARIANCE,
    boundary=Boundary.HESTON,
    initial_state=lambda p: p.v0,
    validate=validate,
    factor_coefficients=factor_coefficients,
    suggest_width=suggest_width,
    deterministic_variance=deterministic_variance,
    stationary_moments=stationary_moments,
)
