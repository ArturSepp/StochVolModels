"""Signed Ornstein–Uhlenbeck volatility with a leverage term that changes sign."""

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
    origin,
    positive,
    validate_noise,
)
from .params import GaussianVolParams


def validate(p: GaussianVolParams) -> None:
    """Check the money-market pricing domain independently of grid resolution."""
    validate_noise(p.rho, p.volvol)
    positive(kappa=p.kappa)
    finite(sigma0=p.sigma0, theta=p.theta)


def suggest_width(p: GaussianVolParams) -> float:
    """Return the prototype half-width about the initial state for validated inputs."""
    return abs(p.sigma0 - p.theta) + 8 * p.volvol / np.sqrt(2 * p.kappa)


def factor_coefficients(p: GaussianVolParams, y: np.ndarray) -> FactorCoefficients:
    """Evaluate the local rates in signed volatility increments.

    Parameters
    ----------
    p : GaussianVolParams
        Validated money-market parameters.
    y : np.ndarray
        State displacements from the initial level.

    Returns
    -------
    FactorCoefficients
        Drift, variance rate, signed covariance with log return and asset variance.
    """
    s = p.sigma0 + y
    return FactorCoefficients(
        p.kappa * (p.theta - s), np.full(y.shape, p.volvol**2), p.rho * p.volvol * s, s**2
    )


def deterministic_variance(p: GaussianVolParams, times: np.ndarray) -> np.ndarray | None:
    """Integrate the deterministic variance at each maturity, or return None for diffusion."""
    if p.volvol != 0:
        return None
    return integrate_variance(
        times, lambda t: (p.theta + (p.sigma0 - p.theta) * np.exp(-p.kappa * t))**2
    )


def stationary_moments(p: GaussianVolParams) -> VarianceMoments:
    """Return stationary E[V] and E[V²] under the money-market dynamics."""
    validate(p)
    v = p.volvol**2 / (2 * p.kappa)
    return VarianceMoments(p.theta**2 + v, p.theta**4 + 6 * p.theta**2 * v + 3 * v**2)


SPEC: FactorSpec[GaussianVolParams] = FactorSpec(
    coordinate=Coordinate.SIGNED_VOLATILITY,
    boundary=Boundary.NEUMANN,
    initial_state=origin,
    validate=validate,
    factor_coefficients=factor_coefficients,
    suggest_width=suggest_width,
    deterministic_variance=deterministic_variance,
    stationary_moments=stationary_moments,
)
