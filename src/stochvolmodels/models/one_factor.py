"""Time-homogeneous one-factor diffusions under the money-market measure.

Time is in years. For log forward return X, dX = -s² dt/2 + s dW.
The factor Brownian motion Z has correlation rho with W. Variance parameters
are annualised variances, and sigma parameters are annualised volatilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.integrate import quad_vec

from stochvolmodels.models.base import ModelParams
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv.params import LogSvParams


@dataclass
class GaussianVolParams(ModelParams):
    """Signed loading s = Y with dY = kappa (theta - Y) dt + volvol dZ."""

    sigma0: float
    theta: float
    kappa: float
    volvol: float
    rho: float


@dataclass
class ExpOUParams(ModelParams):
    """s = exp(Y), dY = kappa (m - Y) dt + volvol dZ. The mean m is in log units."""

    sigma0: float
    m: float
    kappa: float
    volvol: float
    rho: float


@dataclass
class GarchDiffusionParams(ModelParams):
    """s = sqrt(V), dV = kappa (theta - V) dt + volvol V dZ."""

    v0: float
    theta: float
    kappa: float
    volvol: float
    rho: float


@dataclass
class ThreeHalvesParams(ModelParams):
    """s = sqrt(V), dV = (a V - c V²) dt + volvol V^(3/2) dZ."""

    v0: float
    a: float
    c: float
    volvol: float
    rho: float


OneFactorParams = (HestonParams | GaussianVolParams | ExpOUParams | LogSvParams
                   | GarchDiffusionParams | ThreeHalvesParams)


class FactorCoefficients(NamedTuple):
    """Local rates of the factor drift, its variance, Cov(dX,dY) and Var(dX)."""

    drift: np.ndarray
    variance: np.ndarray
    covariance: np.ndarray
    return_variance: np.ndarray


def _finite(*values: float) -> None:
    real = (int, float, np.integer, np.floating)
    if any(isinstance(x, bool) or not isinstance(x, real) or not np.isfinite(x) for x in values):
        raise ValueError("one-factor parameters must be finite real scalars")


def factor_width(p: OneFactorParams) -> float:
    """Check the pricing domain and suggest a truncation for the state coordinate.

    The width is the upper variance for Heston and the half-width around the
    initial state otherwise. A true forward martingale is required for the
    vanilla inversion. No Feller restriction is imposed at Heston's origin.
    """
    if isinstance(p, LogSvParams):
        _finite(p.sigma0, p.theta, p.kappa1, p.kappa2, p.beta, p.volvol, p.H)
        if p.H != 0.5 or p.vol_backbone is not None:
            raise ValueError("require Markov LogSV with unit backbone")
        if min(p.sigma0, p.theta) <= 0 or min(p.kappa1, p.kappa2, p.volvol) < 0:
            raise ValueError("require positive LogSV levels and nonnegative rates and volvol")
        if p.beta > p.kappa2:
            raise ValueError("LogSV martingale condition requires beta <= kappa2")
        return max(4.5, abs(np.log(p.theta / p.sigma0)) + 2.0)
    if not isinstance(p, (HestonParams, GaussianVolParams, ExpOUParams,
                          GarchDiffusionParams, ThreeHalvesParams)):
        raise TypeError("unsupported one-factor parameters")
    _finite(p.rho, p.volvol)
    if abs(p.rho) > 1 or p.volvol < 0:
        raise ValueError("require |rho| <= 1 and nonnegative volvol")
    if isinstance(p, ThreeHalvesParams):
        _finite(p.v0, p.a, p.c)
        if min(p.v0, p.a, p.c) <= 0:
            raise ValueError("require positive v0, a and c")
        if p.c + 0.5 * p.volvol**2 < p.rho * p.volvol:
            raise ValueError("3/2 martingale condition requires c + volvol²/2 >= rho volvol")
        return max(6.0, abs(np.log(p.a / (p.c * p.v0))) + 2.0)
    _finite(p.kappa)
    if p.kappa <= 0:
        raise ValueError("require positive kappa")
    if isinstance(p, GaussianVolParams):
        _finite(p.sigma0, p.theta)
        return abs(p.sigma0 - p.theta) + 8 * p.volvol / np.sqrt(2 * p.kappa)
    if isinstance(p, (ExpOUParams, GarchDiffusionParams)) and p.rho > 0 and p.volvol > 0:
        raise ValueError("martingale condition requires rho <= 0")
    if isinstance(p, ExpOUParams):
        _finite(p.sigma0, p.m)
        if p.sigma0 <= 0:
            raise ValueError("require positive sigma0")
        return abs(np.log(p.sigma0) - p.m) + 8 * p.volvol / np.sqrt(2 * p.kappa)
    _finite(p.v0, p.theta)
    if p.theta <= 0 or p.v0 < 0:
        raise ValueError("require positive theta and nonnegative v0")
    if isinstance(p, HestonParams):
        return max(5 * p.v0, 5 * p.theta + 8 * p.volvol**2 / p.kappa)
    if p.v0 == 0:
        raise ValueError("log variance requires positive v0")
    return max(5.0, abs(np.log(p.theta / p.v0)) + 2.0)


def factor_coefficients(p: OneFactorParams, y: np.ndarray) -> FactorCoefficients:
    """Evaluate the local rates at validated collocation states.

    Heston uses variance. Other coordinates are increments from the initial
    signed volatility, log volatility or log variance. LogSV follows Sepp and
    Rakhmonov (2023), Eqs. (2.1)–(2.3), with kappa2=0 for linear drift.
    Its volvol is the *orthogonal* diffusion loading. The other models use
    total factor diffusion loadings. The covariance retains the sign of s.
    """
    nu2 = p.volvol**2
    if isinstance(p, HestonParams):
        return FactorCoefficients(p.kappa * (p.theta - y), nu2 * y, p.rho * p.volvol * y, y)
    if isinstance(p, GaussianVolParams):
        s = p.sigma0 + y
        return FactorCoefficients(p.kappa * (p.theta - s), np.full_like(y, nu2),
                                  p.rho * p.volvol * s, s**2)
    if isinstance(p, ExpOUParams):
        s = p.sigma0 * np.exp(y)
        drift = p.kappa * (p.m - np.log(p.sigma0) - y)
        return FactorCoefficients(drift, np.full_like(y, nu2), p.rho * p.volvol * s, s**2)
    if isinstance(p, LogSvParams):
        s = p.sigma0 * np.exp(y)
        nu2 += p.beta**2
        drift = (p.kappa1 + p.kappa2 * s) * (p.theta / s - 1) - 0.5 * nu2
        return FactorCoefficients(drift, np.full_like(y, nu2), p.beta * s, s**2)
    if isinstance(p, GarchDiffusionParams):
        v = p.v0 * np.exp(y)
        drift = p.kappa * (p.theta / v - 1) - 0.5 * nu2
        return FactorCoefficients(drift, np.full_like(y, nu2), p.rho * p.volvol * np.sqrt(v), v)
    if isinstance(p, ThreeHalvesParams):
        v = p.v0 * np.exp(y)
        drift = p.a - (p.c + 0.5 * nu2) * v
        return FactorCoefficients(drift, nu2 * v, p.rho * p.volvol * v, v)
    raise TypeError("unsupported one-factor parameters")


def deterministic_variance(p: OneFactorParams, times: np.ndarray) -> np.ndarray | None:
    """Return integrated variance in the zero-noise limit, or None for a diffusion.

    Use the deterministic factor flow. Quadrature integrates its squared asset
    loading over each maturity. For LogSV both noise loadings must vanish.
    """
    if p.volvol != 0 or (isinstance(p, LogSvParams) and p.beta != 0):
        return None

    def variance(u):
        t = times * u
        if isinstance(p, (HestonParams, GarchDiffusionParams)):
            return p.theta + (p.v0 - p.theta) * np.exp(-p.kappa * t)
        if isinstance(p, GaussianVolParams):
            return (p.theta + (p.sigma0 - p.theta) * np.exp(-p.kappa * t))**2
        if isinstance(p, ExpOUParams):
            return np.exp(2 * (p.m + (np.log(p.sigma0) - p.m) * np.exp(-p.kappa * t)))
        if isinstance(p, ThreeHalvesParams):
            return 1 / (np.exp(-p.a * t) / p.v0 - (p.c / p.a) * np.expm1(-p.a * t))
        speed = p.kappa1 + p.kappa2 * p.theta
        gap = p.sigma0 - p.theta
        decay = np.exp(-speed * t)
        integral = -np.expm1(-speed * t) / speed if speed else t
        return (p.theta + gap * decay / (1 + p.kappa2 * gap * integral))**2

    value, _, info = quad_vec(variance, 0.0, 1.0, epsabs=1e-14, epsrel=1e-12, full_output=True)
    if not info.success or not np.isfinite(value).all():
        raise FloatingPointError("deterministic integrated variance failed to converge")
    return times * value
