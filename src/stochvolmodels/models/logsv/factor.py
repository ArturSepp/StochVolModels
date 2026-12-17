"""Linear and quadratic LogSV with separate return and residual loadings."""

from __future__ import annotations

import numpy as np
from scipy.special import kve

from stochvolmodels.models._factor import (
    Boundary,
    Coordinate,
    FactorCoefficients,
    FactorSpec,
    VarianceMoments,
    finite,
    integrate_variance,
    origin,
)
from .params import LogSvParams


def validate(p: LogSvParams) -> None:
    """Check the money-market pricing domain independently of grid resolution."""
    finite(sigma0=p.sigma0, theta=p.theta, kappa1=p.kappa1, kappa2=p.kappa2,
           beta=p.beta, volvol=p.volvol, H=p.H)
    if p.H != 0.5 or p.vol_backbone is not None:
        raise ValueError(f"require Markov LogSV with unit backbone, got {p.H=}, {p.vol_backbone=}")
    if min(p.sigma0, p.theta) <= 0 or min(p.kappa1, p.kappa2, p.volvol) < 0:
        raise ValueError(f"invalid LogSV levels, rates or residual loading: {p.sigma0=}, "
                         f"{p.theta=}, {p.kappa1=}, {p.kappa2=}, {p.volvol=}")
    if p.beta > p.kappa2:
        raise ValueError(f"require beta <= kappa2 for a martingale, got {p.beta=}, {p.kappa2=}")


def suggest_width(p: LogSvParams) -> float:
    """Return the prototype half-width about the initial state for validated inputs."""
    return max(4.5, abs(np.log(p.theta / p.sigma0)) + 2.0)


def factor_coefficients(p: LogSvParams, y: np.ndarray) -> FactorCoefficients:
    """Evaluate the local rates in log volatility increments.

    Apply Itô's formula to Sepp and Rakhmonov (2023), Eq. (3.12).
    Both noise loadings enter the log drift. Only beta drives covariance.

    Parameters
    ----------
    p : LogSvParams
        Validated money-market parameters.
    y : np.ndarray
        State displacements from the initial level.

    Returns
    -------
    FactorCoefficients
        Drift, variance rate, signed covariance with log return and asset variance.
    """
    s = p.sigma0 * np.exp(y)
    nu2 = p.volvol**2 + p.beta**2
    drift = (p.kappa1 + p.kappa2 * s) * (p.theta / s - 1) - 0.5 * nu2
    return FactorCoefficients(drift, np.full(y.shape, nu2), p.beta * s, s**2)


def deterministic_variance(p: LogSvParams, times: np.ndarray) -> np.ndarray | None:
    """Integrate the deterministic variance at each maturity, or return None for diffusion."""
    if p.volvol != 0 or p.beta != 0:
        return None

    def variance(t: np.ndarray) -> np.ndarray:
        """Evaluate instantaneous variance along the deterministic volatility path."""
        speed = p.kappa1 + p.kappa2 * p.theta
        gap = p.sigma0 - p.theta
        decay = np.exp(-speed * t)
        integral = -np.expm1(-speed * t) / speed if speed else t
        return (p.theta + gap * decay / (1 + p.kappa2 * gap * integral))**2

    return integrate_variance(times, variance)


def stationary_moments(p: LogSvParams) -> VarianceMoments:
    """Return stationary E[V] and E[V²] under the money-market dynamics."""
    validate(p)
    noise = p.beta**2 + p.volvol**2
    if p.kappa1 == p.kappa2 == 0:
        raise ValueError("no unique positive stationary law for kappa1=kappa2=0")
    if noise == 0:
        return VarianceMoments(p.theta**2, p.theta**4)
    if p.kappa2 == 0:
        # The inverse-gamma law of sigma requires finite fourth moment.
        r = noise / (2 * p.kappa1)
        if 3 * noise >= 2 * p.kappa1:
            raise ValueError(f"infinite second moment of variance for {noise=}, {p.kappa1=}")
        return VarianceMoments(
            p.theta**2 / (1 - r), p.theta**4 / ((1 - r) * (1 - 2*r) * (1 - 3*r))
        )

    # The positive stationary density is proportional to s^(h-1) exp(-a/s - c*s).
    h = 2 * (p.kappa2 * p.theta - p.kappa1) / noise - 1
    c = 2 * p.kappa2 / noise
    if p.kappa1 == 0:
        if h <= 0:
            raise ValueError(f"no positive stationary gamma law for {h=}")
        mean = h * (h + 1) / c**2
        return VarianceMoments(mean, mean * (h + 2) * (h + 3) / c**2)
    a = 2 * p.kappa1 * p.theta / noise
    z = 2 * np.sqrt(a * c)
    normalizer = kve(h, z)
    if not np.isfinite(normalizer) or normalizer <= 0:
        raise FloatingPointError(f"unresolved stationary LogSV density at {h=}, {z=}")
    mean = (a / c) * kve(h + 2, z) / normalizer
    second = (a / c)**2 * kve(h + 4, z) / normalizer
    if not np.isfinite([mean, second]).all():
        raise FloatingPointError(f"unresolved stationary LogSV moments at {h=}, {z=}")
    return VarianceMoments(mean, second)


SPEC: FactorSpec[LogSvParams] = FactorSpec(
    coordinate=Coordinate.LOG_VOLATILITY,
    boundary=Boundary.LOG_LEVEL,
    initial_state=origin,
    validate=validate,
    factor_coefficients=factor_coefficients,
    suggest_width=suggest_width,
    deterministic_variance=deterministic_variance,
    stationary_moments=stationary_moments,
)
