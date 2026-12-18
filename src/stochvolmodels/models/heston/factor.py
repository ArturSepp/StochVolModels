"""Heston square-root variance under the money-market measure.

Time is in years. Both v0 and theta are annualised variances. In Heston
(1993), the variance law in pricing parameters is
dV = kappa (theta - V) dt + volvol sqrt(V) dZ. The return loading sqrt(V)
gives log-return covariance rate rho volvol V with the factor.

Use the variance level on [0, width]. At zero both diffusions vanish and
the variance drift is kappa theta. The grid retains this limiting equation
and continues linearly at the cap. Pricing allows zero initial variance and
an attainable origin. The Feller condition is a separate diagnostic.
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
    positive,
    validate_noise,
)
from .params import HestonParams


def validate(p: HestonParams) -> None:
    """Check the pricing domain before building a grid.

    Parameters
    ----------
    p : HestonParams
        Native parameters under the money-market measure.

    Raises
    ------
    ValueError
        For negative variance, nonpositive kappa or theta, or invalid noise.
    """
    validate_noise(p.rho, p.volvol)
    positive(kappa=p.kappa, theta=p.theta)
    finite(v0=p.v0)
    if p.v0 < 0:
        raise ValueError(f"require nonnegative v0, got {p.v0!r}")


def suggest_width(p: HestonParams) -> float:
    """Choose a starting domain for the transform.

    Parameters
    ----------
    p : HestonParams
        Native parameters under the money-market measure.

    Returns
    -------
    float
        Upper variance endpoint, strictly above the initial variance.
    """
    return max(5 * p.v0, 5 * p.theta + 8 * p.volvol**2 / p.kappa)


def factor_coefficients(p: HestonParams, y: np.ndarray) -> FactorCoefficients:
    """Evaluate the local rates in variance.

    Parameters
    ----------
    p : HestonParams
        Validated money-market parameters.
    y : np.ndarray
        Nonnegative variance nodes, including zero even when inaccessible.

    Returns
    -------
    FactorCoefficients
        Drift, variance rate, signed covariance with log return and asset variance.
    """
    return FactorCoefficients(
        p.kappa * (p.theta - y), p.volvol**2 * y, p.rho * p.volvol * y, y
    )


def deterministic_variance(p: HestonParams, times: np.ndarray) -> np.ndarray | None:
    """Integrate the zero-noise variance trajectory.

    Parameters
    ----------
    p : HestonParams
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


def stationary_moments(p: HestonParams) -> VarianceMoments:
    """Evaluate the stationary mean and second raw moment of variance.

    Parameters
    ----------
    p : HestonParams
        Native parameters under the money-market measure.

    Returns
    -------
    VarianceMoments
        Mean theta and second moment theta (theta + volvol² / (2 kappa)).
    """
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
