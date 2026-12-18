"""GARCH diffusion for annualised variance under the money-market measure.

With time in years, dV = kappa (theta - V) dt + volvol V dZ. Supply v0
and theta as variances. For y = log(V/v0), the log drift includes the
correction -volvol²/2 and the asset loading is sqrt(V). At the two grid
ends continue the transform in V near zero and in 1/V at high variance.

Positive noise requires rho <= 0 for pricing. The additional inequality
volvol² < 2 kappa is needed for E[V²] in stationarity. It does not
restrict the generator. With zero noise V reverts exponentially to theta.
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
from .params import GarchDiffusionParams


def validate(p: GarchDiffusionParams) -> None:
    """Check the pricing domain before building a grid.

    Parameters
    ----------
    p : GarchDiffusionParams
        Native parameters under the money-market measure.

    Raises
    ------
    ValueError
        For nonpositive levels or speed, invalid noise or positive rho with noise.
    """
    validate_noise(p.rho, p.volvol)
    positive(kappa=p.kappa, theta=p.theta, v0=p.v0)
    if p.rho > 0 and p.volvol > 0:
        raise ValueError(f"martingale condition requires rho <= 0, got {p.rho=}, {p.volvol=}")


def suggest_width(p: GarchDiffusionParams) -> float:
    """Choose a starting domain for the transform.

    Parameters
    ----------
    p : GarchDiffusionParams
        Native parameters under the money-market measure.

    Returns
    -------
    float
        Log-variance half-width of at least five, including the target displacement.
    """
    return max(5.0, abs(np.log(p.theta / p.v0)) + 2.0)


def factor_coefficients(p: GarchDiffusionParams, y: np.ndarray) -> FactorCoefficients:
    """Evaluate the local rates in log variance increments.

    Parameters
    ----------
    p : GarchDiffusionParams
        Validated money-market parameters.
    y : np.ndarray
        State displacements from the initial level.

    Returns
    -------
    FactorCoefficients
        Drift, variance rate, signed covariance with log return and asset variance.
    """
    v = p.v0 * np.exp(y)
    drift = p.kappa * (p.theta / v - 1) - 0.5 * p.volvol**2
    return FactorCoefficients(
        drift, np.full(y.shape, p.volvol**2), p.rho * p.volvol * np.sqrt(v), v
    )


def deterministic_variance(p: GarchDiffusionParams, times: np.ndarray) -> np.ndarray | None:
    """Integrate the zero-noise variance trajectory.

    Parameters
    ----------
    p : GarchDiffusionParams
        Native parameters under the money-market measure.
    times : np.ndarray
        Nonnegative maturities in years.

    Returns
    -------
    np.ndarray or None
        Integrated mean-reverting variance, or None for positive volvol.
    """
    if p.volvol != 0:
        return None
    return integrate_variance(
        times, lambda t: p.theta + (p.v0 - p.theta) * np.exp(-p.kappa * t)
    )


def stationary_moments(p: GarchDiffusionParams) -> VarianceMoments:
    """Evaluate the stationary mean and second raw moment of variance.

    Parameters
    ----------
    p : GarchDiffusionParams
        Native parameters under the money-market measure.

    Returns
    -------
    VarianceMoments
        Mean theta and second moment theta² / (1 - volvol² / (2 kappa)).
        A divergent second moment raises ValueError.
    """
    validate(p)
    usage = p.volvol**2 / (2 * p.kappa)
    if usage >= 1:
        raise ValueError(f"infinite second moment of variance for {p.volvol=}, {p.kappa=}")
    return VarianceMoments(p.theta, p.theta**2 / (1 - usage))


SPEC: FactorSpec[GarchDiffusionParams] = FactorSpec(
    coordinate=Coordinate.LOG_VARIANCE,
    boundary=Boundary.LOG_LEVEL,
    initial_state=origin,
    validate=validate,
    factor_coefficients=factor_coefficients,
    suggest_width=suggest_width,
    deterministic_variance=deterministic_variance,
    stationary_moments=stationary_moments,
)
