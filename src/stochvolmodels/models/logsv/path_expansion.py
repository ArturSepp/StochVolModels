"""Path-centred polynomial expansion of the LogSV return transform.

Sepp and Rakhmonov (2023), Section 4, write the logarithm of the transform
E[exp(-Phi X_tau)] as a polynomial in Y = sigma - theta. Its coefficients
solve the quadratic ODE system of Eq. (4.14), truncated at Y^2 (Eq. (4.16))
or Y^4 (Eq. (4.24)), and the polynomial is evaluated at sigma0 - theta.
The truncation error grows with the distance of sigma0 from theta and with
the volatility noise over the horizon.

This module derives the same system for a general centre c(t) and degree N.
Write sigma = c(t) + Y and log G = sum_k A_k(tau) Y^k with k = 0..N. Under the
money-market measure, with dX = -sigma^2/2 dt + sigma dW and
d sigma = mu(sigma) dt + sigma (beta dW + volvol dZ), where
mu(s) = (kappa1 + kappa2 s)(theta - s), the coefficients solve

    dA/dtau = [Y^0..Y^N] of  phi (phi + 1) s2 / 2
              + (mu(c + Y) - c') g_Y + vartheta^2 s2 (g_YY + g_Y^2) / 2
              - beta phi s2 g_Y,

with s2 = (c + Y)^2, g = sum_k A_k Y^k, vartheta^2 = beta^2 + volvol^2,
A(0) = 0 and calendar time t = T - tau in c(t). Powers above N are dropped,
which is the truncation of Eq. (4.13). The centre THETA with N = 4 gives
Eq. (4.24) and N = 2 gives Eq. (4.16).

The centre PATH is the zero-noise volatility path m(t) from sigma0, with
dm/dt = mu(m). The drift term then vanishes at Y = 0 for all t, the
transform is exp(A_0(T)), and with zero noise the result is the exact
log-normal transform of the integrated deterministic variance. Centring and
the degree are extensions of this package; the published article uses
THETA. Neither certifies accuracy. A polynomial in volatility represents the
transform only while the noise over the horizon, (beta^2 + volvol^2) T, is
small. Raising the degree can make the result worse when it is not.

Reference
---------
A. Sepp and P. Rakhmonov (2023), Log-normal Stochastic Volatility Model with
Quadratic Drift, International Journal of Theoretical and Applied Finance
26(8), 2450003. Equation numbers refer to the published article.
"""

from __future__ import annotations

from enum import Enum

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp

from stochvolmodels.models.logsv.factor import validate
from stochvolmodels.models.logsv.params import LogSvParams

DEFAULT_DEGREE = 6
MAX_DEGREE = 12
MODULUS_TOL = 1e-10


class ExpansionCenter(str, Enum):
    """Centre of the polynomial in volatility.

    THETA is the constant drift level of Sepp and Rakhmonov (2023), Eq. (3.32).
    SIGMA0 is the constant initial volatility. PATH is the zero-noise path
    from sigma0, along which the drift of Y vanishes at Y = 0.
    """

    THETA = "theta"
    SIGMA0 = "sigma0"
    PATH = "path"


_MODES = {ExpansionCenter.THETA: 0, ExpansionCenter.SIGMA0: 1, ExpansionCenter.PATH: 2}


@njit(cache=False)
def _path(t: float, sigma0: float, theta: float, kappa1: float,
          kappa2: float) -> tuple[float, float]:
    """Zero-noise volatility and its time derivative at calendar time t."""
    kappa = kappa1 + kappa2 * theta
    z0 = theta - sigma0
    if kappa == 0.0 or z0 == 0.0:
        return sigma0, (kappa1 + kappa2 * sigma0) * z0
    decay = np.exp(-kappa * t)
    z = z0 * decay / (1.0 - (kappa2 / kappa) * z0 * (1.0 - decay))
    m = theta - z
    return m, (kappa1 + kappa2 * m) * z


def deterministic_vol_path(params: LogSvParams, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero-noise volatility path m(t) from sigma0 and its derivative.

    With 1/z for z = theta - m the drift dm/dt = (kappa1 + kappa2 m)(theta - m)
    of Sepp and Rakhmonov (2023), Eq. (3.12), becomes linear, so

        z(t) = z0 e^(-kappa t) / (1 - (kappa2 / kappa) z0 (1 - e^(-kappa t))),

    with kappa = kappa1 + kappa2 theta and z0 = theta - sigma0. The
    denominator stays positive for nonnegative speeds and positive levels.

    Parameters
    ----------
    params : LogSvParams
        Money-market parameters; only sigma0, theta, kappa1 and kappa2 enter.
    t : np.ndarray
        Nonnegative calendar times in years.

    Returns
    -------
    m, dm : np.ndarray
        Volatility and its time derivative, with the shape of ``t``.
    """
    t = np.asarray(t, dtype=float)
    if not np.isfinite(t).all() or np.any(t < 0):
        raise ValueError(f"expected finite nonnegative times, got {t!r}")
    pairs = [_path(float(x), params.sigma0, params.theta, params.kappa1, params.kappa2)
             for x in t.ravel()]
    m = np.array([a for a, _ in pairs], dtype=float).reshape(t.shape)
    dm = np.array([b for _, b in pairs], dtype=float).reshape(t.shape)
    return m, dm


@njit(cache=False)
def _rhs(tau: float, a: np.ndarray, mode: int, ttm: float, sigma0: float, theta: float,
         kappa1: float, kappa2: float, beta: float, vartheta2: float,
         phi: complex) -> np.ndarray:
    """Coefficients of Y^0..Y^N of the generator applied to the polynomial exponent."""
    n = a.shape[0]
    top = n - 1
    if mode == 0:
        c, dc = theta, 0.0
    elif mode == 1:
        c, dc = sigma0, 0.0
    else:
        c, dc = _path(ttm - tau, sigma0, theta, kappa1, kappa2)
    gy = np.zeros(n, dtype=np.complex128)
    gyy = np.zeros(n, dtype=np.complex128)
    for j in range(top):
        gy[j] = (j + 1) * a[j + 1]
    for j in range(top - 1):
        gyy[j] = (j + 2) * (j + 1) * a[j + 2]
    square = np.zeros(n, dtype=np.complex128)
    for i in range(top):
        for j in range(top - i + 1):
            if j < top:
                square[i + j] += gy[i] * gy[j]
    s2 = (c * c, 2.0 * c, 1.0)
    drift = ((kappa1 + kappa2 * c) * (theta - c) - dc,
             kappa2 * (theta - c) - (kappa1 + kappa2 * c),
             -kappa2)
    free = 0.5 * phi * (phi + 1.0)
    out = np.zeros(n, dtype=np.complex128)
    for k in range(n):
        acc = 0j
        for i in range(3):
            if i > k:
                break
            r = k - i
            acc += (drift[i] * gy[r] + 0.5 * vartheta2 * s2[i] * (gyy[r] + square[r])
                    - beta * phi * s2[i] * gy[r])
            if r == 0:
                acc += free * s2[i]
        out[k] = acc
    return out


def path_expansion_logs(params: LogSvParams, ttms: np.ndarray, phi: np.ndarray, *,
                        center: ExpansionCenter = ExpansionCenter.PATH,
                        degree: int = DEFAULT_DEGREE) -> np.ndarray:
    """Logarithm of the expanded return transform on a maturity and frequency grid.

    Each maturity is integrated separately from the terminal condition, because
    the PATH centre depends on calendar time. The log modulus is checked before
    exponentiation: for -1 <= Re(phi) <= 0 the exact transform has modulus at
    most one, so a larger value identifies an expansion failure.

    Parameters
    ----------
    params : LogSvParams
        Money-market parameters with H = 0.5, no backbone and beta <= kappa2.
    ttms : np.ndarray
        Nonnegative maturities in years. A zero maturity gives a zero log.
    phi : np.ndarray
        Complex frequencies with -1 <= Re(phi) <= 0, conjugate to the log
        forward return. Option pricing uses Re(phi) = -1/2, Eq. (5.4).
    center : ExpansionCenter
        PATH by default. THETA reproduces the published expansion.
    degree : int
        Polynomial degree N between 2 and 12. Six by default; four with THETA
        is the second-order expansion of Eq. (4.24).

    Returns
    -------
    np.ndarray
        Complex array with shape ``(len(ttms), len(phi))``.

    Raises
    ------
    TypeError, ValueError
        For an invalid centre, degree, grid or parameter set.
    FloatingPointError
        If a coefficient solve stops early or is nonfinite, or if the log
        modulus exceeds log(1 + 1e-10). The message names expiry and u.
    """
    if not isinstance(params, LogSvParams):
        raise TypeError(f"expected LogSvParams, got {type(params).__name__}")
    validate(params)
    if not isinstance(center, ExpansionCenter):
        raise TypeError(f"expected ExpansionCenter, got {center!r}")
    if (isinstance(degree, bool) or not isinstance(degree, (int, np.integer))
            or not 2 <= degree <= MAX_DEGREE):
        raise ValueError(f"degree must be an integer from 2 to {MAX_DEGREE}, got {degree!r}")
    times = np.asarray(ttms, dtype=float)
    z = np.asarray(phi, dtype=complex)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError(f"expected finite nonnegative maturities, got {times!r}")
    if (z.ndim != 1 or not z.size or not np.isfinite(z).all()
            or (z.real < -1).any() or (z.real > 0).any()):
        raise ValueError(f"expected a vector with -1 <= Re(phi) <= 0, got {z!r}")
    mode = _MODES[center]
    vartheta2 = params.beta ** 2 + params.volvol ** 2
    offset = params.sigma0 - params.theta if center is ExpansionCenter.THETA else 0.0
    powers = offset ** np.arange(int(degree) + 1)
    logs = np.zeros((times.size, z.size), dtype=complex)
    for j, w in enumerate(z):
        if w == 0 or w == -1:
            continue
        for i, t in enumerate(times):
            if t == 0:
                continue
            at = f"expiry={t:g}, u={w.imag:g}"
            sol = solve_ivp(_rhs, (0., t), np.zeros(int(degree) + 1, dtype=complex),
                            args=(mode, float(t), params.sigma0, params.theta, params.kappa1,
                                  params.kappa2, params.beta, vartheta2, complex(w)),
                            method="DOP853", rtol=1e-11, atol=1e-13)
            if (not sol.success or not len(sol.t) or sol.t[-1] != t
                    or not np.isfinite(sol.y).all()):
                reached = sol.t[-1] if len(sol.t) else None
                raise FloatingPointError(
                    f"incomplete coefficient ODE at {at}, reached={reached}: {sol.message}"
                )
            log = sol.y[:, -1] @ powers
            if not np.isfinite(log) or log.real > np.log1p(MODULUS_TOL):
                raise FloatingPointError(f"invalid log modulus {log.real:g} at {at}")
            logs[i, j] = log
    return logs
