"""Signed Ornstein–Uhlenbeck (OU) volatility under the money-market measure.

With time in years, ds = kappa (theta - s) dt + volvol dZ. The annualised
return loading s can cross zero. On the real line use y = s - sigma0.
The return variance is s² while the log-return covariance rate with y is
rho volvol s. Taking the absolute value of s changes this covariance.

SPEC imposes zero slope at both grid ends. With no diffusion the loading
reverts exponentially, so integrate its square even if it changes sign.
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
from .params import GaussianVolParams


def validate(p: GaussianVolParams) -> None:
    """Check the pricing domain before building a grid.

    Parameters
    ----------
    p : GaussianVolParams
        Native parameters under the money-market measure.

    Raises
    ------
    ValueError
        For nonpositive kappa, negative noise, invalid correlation or nonfinite inputs.
    """
    validate_noise(p.rho, p.volvol)
    positive(kappa=p.kappa)
    finite(sigma0=p.sigma0, theta=p.theta)


def suggest_width(p: GaussianVolParams) -> float:
    """Choose a starting domain for the transform.

    Parameters
    ----------
    p : GaussianVolParams
        Native parameters under the money-market measure.

    Returns
    -------
    float
        Half-width in volatility units, allowing for mean reversion and eight
        stationary standard deviations. A constant loading gives zero.
    """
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
    """Integrate the zero-noise variance trajectory.

    Parameters
    ----------
    p : GaussianVolParams
        Native parameters under the money-market measure.
    times : np.ndarray
        Nonnegative maturities in years.

    Returns
    -------
    np.ndarray or None
        Cumulative squared loading per maturity, or None when volvol is positive.
    """
    if p.volvol != 0:
        return None
    return integrate_variance(
        times, lambda t: (p.theta + (p.sigma0 - p.theta) * np.exp(-p.kappa * t))**2
    )


def stationary_moments(p: GaussianVolParams) -> VarianceMoments:
    """Evaluate the stationary mean and second raw moment of variance.

    Parameters
    ----------
    p : GaussianVolParams
        Native parameters under the money-market measure.

    Returns
    -------
    VarianceMoments
        E[s²] and E[s⁴] for a normal s with variance volvol² / (2 kappa).
    """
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
