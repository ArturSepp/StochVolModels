"""Exponential OU volatility under the money-market measure.

For annualised volatility s > 0 and time in years, L = log(s) follows
dL = kappa (m - L) dt + volvol dZ. Supply sigma0 in levels and m in log
units. The grid coordinate is y = L - log(sigma0). The asset loading is
sigma0 exp(y). SPEC uses zero slope at the two remote ends of the grid.

For positive noise, pricing requires rho <= 0. This restriction concerns
the asset martingale. The lognormal stationary moments follow from the
Gaussian law of L. With zero noise L reverts deterministically to m.
"""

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
    """Check the pricing domain before building a grid.

    Parameters
    ----------
    p : ExpOUParams
        Native parameters under the money-market measure.

    Raises
    ------
    ValueError
        For invalid levels, rates or noise, or positive rho with positive volvol.
    """
    validate_noise(p.rho, p.volvol)
    positive(kappa=p.kappa, sigma0=p.sigma0)
    finite(m=p.m)
    if p.rho > 0 and p.volvol > 0:
        raise ValueError(f"martingale condition requires rho <= 0, got {p.rho=}, {p.volvol=}")


def suggest_width(p: ExpOUParams) -> float:
    """Choose a starting domain for the transform.

    Parameters
    ----------
    p : ExpOUParams
        Native parameters under the money-market measure.

    Returns
    -------
    float
        Half-width in log units covering the target displacement plus eight
        stationary standard deviations.
    """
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
    """Integrate the zero-noise variance trajectory.

    Parameters
    ----------
    p : ExpOUParams
        Native parameters under the money-market measure.
    times : np.ndarray
        Nonnegative maturities in years.

    Returns
    -------
    np.ndarray or None
        Integral of exp(2 L) by maturity, or None when volvol is positive.
    """
    if p.volvol != 0:
        return None
    return integrate_variance(
        times, lambda t: np.exp(2 * (p.m + (np.log(p.sigma0) - p.m) * np.exp(-p.kappa * t)))
    )


def stationary_moments(p: ExpOUParams) -> VarianceMoments:
    """Evaluate the stationary mean and second raw moment of variance.

    Parameters
    ----------
    p : ExpOUParams
        Native parameters under the money-market measure.

    Returns
    -------
    VarianceMoments
        E[exp(2 L)] and E[exp(4 L)] with stationary mean log volatility m.
    """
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
