"""Three-halves diffusion for variance under the money-market measure.

For time in years and annualised variance V, the model is
dV = (a V - c V²) dt + volvol V^(3/2) dZ. The transform uses y = log(V/v0).
The drift of y is a - (c + volvol²/2) V. The log-return covariance rate
is rho volvol V. The low and high grid ends extrapolate in V and 1/V.

Pricing allows equality in c + volvol²/2 >= rho volvol. With zero noise
1/V reverts to c/a. With noise the drift root a/c and the stationary
mean variance differ.
"""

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
    """Check the pricing domain before building a grid.

    Parameters
    ----------
    p : ThreeHalvesParams
        Native parameters under the money-market measure.

    Raises
    ------
    ValueError
        For invalid inputs or c + volvol²/2 below rho times volvol.
    """
    validate_noise(p.rho, p.volvol)
    positive(v0=p.v0, a=p.a, c=p.c)
    if p.c + 0.5 * p.volvol**2 < p.rho * p.volvol:
        raise ValueError(
            f"require c + volvol²/2 >= rho volvol, got {p.c=}, {p.volvol=}, {p.rho=}"
        )


def suggest_width(p: ThreeHalvesParams) -> float:
    """Choose a starting domain for the transform.

    Parameters
    ----------
    p : ThreeHalvesParams
        Native parameters under the money-market measure.

    Returns
    -------
    float
        Log-variance half-width of at least six, covering the positive drift root.
    """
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
    """Integrate the zero-noise variance trajectory.

    Parameters
    ----------
    p : ThreeHalvesParams
        Native parameters under the money-market measure.
    times : np.ndarray
        Nonnegative maturities in years.

    Returns
    -------
    np.ndarray or None
        Integrated logistic variance, or None for positive volvol.
    """
    if p.volvol != 0:
        return None
    return integrate_variance(
        times, lambda t: 1 / (np.exp(-p.a * t) / p.v0 - (p.c / p.a) * np.expm1(-p.a * t))
    )


def stationary_moments(p: ThreeHalvesParams) -> VarianceMoments:
    """Evaluate the stationary mean and second raw moment of variance.

    Parameters
    ----------
    p : ThreeHalvesParams
        Native parameters under the money-market measure.

    Returns
    -------
    VarianceMoments
        Mean a / (c + volvol²/2) and second moment equal to that mean times a/c.
    """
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
