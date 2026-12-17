"""Exponential Ornstein–Uhlenbeck volatility with a log-level target."""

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
from .params import ExpOUParams


def validate(p: ExpOUParams) -> None:
    """Check the money-market pricing domain independently of grid resolution."""
    validate_noise(p.rho, p.volvol)
    positive(kappa=p.kappa, sigma0=p.sigma0)
    finite(m=p.m)
    if p.rho > 0 and p.volvol > 0:
        raise ValueError(f"martingale condition requires rho <= 0, got {p.rho=}, {p.volvol=}")


def suggest_width(p: ExpOUParams) -> float:
    """Return the prototype half-width about the initial state for validated inputs."""
    return abs(np.log(p.sigma0) - p.m) + 8 * p.volvol / np.sqrt(2 * p.kappa)


def factor_coefficients(p: ExpOUParams, y: np.ndarray) -> FactorCoefficients:
    """Evaluate the local rates in log volatility increments.

    Parameters
    ----------
    p : ExpOUParams
        Validated money-market parameters.
    y : np.ndarray
        State displacements from the initial level.

    Returns
    -------
    FactorCoefficients
        Drift, variance rate, signed covariance with log return and asset variance.
    """
    s = p.sigma0 * np.exp(y)
    drift = p.kappa * (p.m - np.log(p.sigma0) - y)
    return FactorCoefficients(drift, np.full(y.shape, p.volvol**2), p.rho * p.volvol * s, s**2)


def deterministic_variance(p: ExpOUParams, times: np.ndarray) -> np.ndarray | None:
    """Integrate the deterministic variance at each maturity, or return None for diffusion."""
    if p.volvol != 0:
        return None
    return integrate_variance(
        times, lambda t: np.exp(2 * (p.m + (np.log(p.sigma0) - p.m) * np.exp(-p.kappa * t)))
    )


def stationary_moments(p: ExpOUParams) -> VarianceMoments:
    """Return stationary E[V] and E[V²] under the money-market dynamics."""
    validate(p)
    v = p.volvol**2 / (2 * p.kappa)
    with np.errstate(over="raise"):
        return VarianceMoments(np.exp(2 * p.m + 2 * v), np.exp(4 * p.m + 8 * v))


SPEC: FactorSpec[ExpOUParams] = FactorSpec(
    coordinate=Coordinate.LOG_VOLATILITY,
    boundary=Boundary.NEUMANN,
    initial_state=origin,
    validate=validate,
    factor_coefficients=factor_coefficients,
    suggest_width=suggest_width,
    deterministic_variance=deterministic_variance,
    stationary_moments=stationary_moments,
)
