"""Three-halves variance dynamics with a quadratic restoring drift."""

from __future__ import annotations

import numpy as np

from stochvolmodels.models._factor import (
    Boundary,
    Coordinate,
    FactorCoefficients,
    FactorSpec,
    VarianceMoments,
    integrate_variance,
    origin,
    positive,
    validate_noise,
)
from .params import ThreeHalvesParams


def validate(p: ThreeHalvesParams) -> None:
    """Check the money-market pricing domain independently of grid resolution."""
    validate_noise(p.rho, p.volvol)
    positive(v0=p.v0, a=p.a, c=p.c)
    if p.c + 0.5 * p.volvol**2 < p.rho * p.volvol:
        raise ValueError(
            f"require c + volvol²/2 >= rho volvol, got {p.c=}, {p.volvol=}, {p.rho=}"
        )


def suggest_width(p: ThreeHalvesParams) -> float:
    """Return the prototype half-width about the initial state for validated inputs."""
    return max(6.0, abs(np.log(p.a / (p.c * p.v0))) + 2.0)


def factor_coefficients(p: ThreeHalvesParams, y: np.ndarray) -> FactorCoefficients:
    """Evaluate the local rates in log variance increments.

    Parameters
    ----------
    p : ThreeHalvesParams
        Validated money-market parameters.
    y : np.ndarray
        State displacements from the initial level.

    Returns
    -------
    FactorCoefficients
        Drift, variance rate, signed covariance with log return and asset variance.
    """
    v = p.v0 * np.exp(y)
    drift = p.a - (p.c + 0.5 * p.volvol**2) * v
    return FactorCoefficients(drift, p.volvol**2 * v, p.rho * p.volvol * v, v)


def deterministic_variance(p: ThreeHalvesParams, times: np.ndarray) -> np.ndarray | None:
    """Integrate the deterministic variance at each maturity, or return None for diffusion."""
    if p.volvol != 0:
        return None
    return integrate_variance(
        times, lambda t: 1 / (np.exp(-p.a * t) / p.v0 - (p.c / p.a) * np.expm1(-p.a * t))
    )


def stationary_moments(p: ThreeHalvesParams) -> VarianceMoments:
    """Return stationary E[V] and E[V²] under the money-market dynamics."""
    validate(p)
    mean = p.a / (p.c + 0.5 * p.volvol**2)
    return VarianceMoments(mean, mean * p.a / p.c)


SPEC: FactorSpec[ThreeHalvesParams] = FactorSpec(
    coordinate=Coordinate.LOG_VARIANCE,
    boundary=Boundary.LOG_LEVEL,
    initial_state=origin,
    validate=validate,
    factor_coefficients=factor_coefficients,
    suggest_width=suggest_width,
    deterministic_variance=deterministic_variance,
    stationary_moments=stationary_moments,
)
