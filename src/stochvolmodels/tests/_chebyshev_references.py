"""Independent analytical and finite-difference benchmarks for one-factor tests.

No collocation, Fourier quadrature or model coefficient code from the new
solver is used here. These are test fixtures for the parameter sets below,
not general-purpose pricers.
"""

import numpy as np
from numba import njit
from scipy.special import loggamma, roots_legendre

from stochvolmodels.models.exp_ou import ExpOUParams
from stochvolmodels.models.garch_diffusion import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.heston.model import HestonModel
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.three_halves import ThreeHalvesParams


def analytical(p, t, phi):
    """Return the affine, exponential-quadratic or reciprocal-CIR solution."""
    if isinstance(p, HestonParams):
        return np.exp(HestonModel(p).log_mgf_grid(ttm=t, phi_grid=phi))
    q = phi * (1 + phi)
    if isinstance(p, GaussianVolParams):
        # F = exp(A + B Y + C Y²). Solve the scalar Riccati equation
        # for C and its linear companion B, then integrate the intercept.
        alpha = p.kappa * p.theta
        d = -p.kappa - phi * p.rho * p.volvol
        r = np.sqrt(d**2 - p.volvol**2 * q)

        def loadings(u):
            # Divide the hyperbolic functions by exp(r u) before evaluating.
            sh = -np.expm1(-2 * r * u) / (2 * r)
            denom = 0.5 * (1 + np.exp(-2 * r * u)) - d * sh
            b = 0.5 * alpha * q * (np.expm1(-r * u) / r)**2 / denom
            return b, 0.5 * q * sh / denom

        nodes, weights = roots_legendre(64)
        b, c = loadings(0.5 * t * (nodes[:, None] + 1))
        a = 0.5 * t * (weights @ (alpha * b + p.volvol**2 * (c + 0.5 * b**2)))
        b, c = loadings(t)
        return np.exp(a + p.sigma0 * b + p.sigma0**2 * c)
    if not isinstance(p, ThreeHalvesParams):
        raise TypeError("no analytical fixture")
    # X = 1/V gives drift b - a X after the Fourier transform. Factoring
    # X^h removes the inverse-state potential. The remaining CIR negative
    # moment is z^h Gamma(d-h)/Gamma(d) exp(-z) 1F1(d-h;d;z).
    nu2 = p.volvol**2
    b = p.c + nu2 + phi * p.rho * p.volvol
    m = b - 0.5 * nu2
    h = (np.sqrt(m**2 - nu2 * q) - m) / nu2
    d = 2 * (b / nu2 + h)
    z = 2 * p.a / (nu2 * p.v0 * np.expm1(p.a * t))
    term = np.ones_like(phi)
    series = term.copy()
    for j in range(1000):
        term *= (d - h + j) / (d + j) * (z / (j + 1))
        series += term
        if np.all(abs(term) < 1e-16 * abs(series)):
            return np.exp(h * np.log(z) + loggamma(d - h) - loggamma(d) - z) * series
    raise ArithmeticError("Kummer series did not converge")


def _mesh(p, n):
    """Use the SDE directly on physical nodes, with reciprocal variance for 3/2."""
    u = np.linspace(-1.0, 1.0, n + 1)
    if isinstance(p, HestonParams):
        v = 2.0 * (0.5 * (u + 1))**2
        return v, p.v0, p.kappa * (p.theta - v), p.volvol * np.sqrt(v), np.sqrt(v), p.rho
    if isinstance(p, GaussianVolParams):
        s = p.sigma0 + 1.3 * u
        return s, p.sigma0, p.kappa * (p.theta - s), np.full_like(s, p.volvol), s, p.rho
    if isinstance(p, ExpOUParams):
        s = p.sigma0 * np.exp(4.2 * u)
        b = s * (p.kappa * (p.m - np.log(s)) + 0.5 * p.volvol**2)
        return s, p.sigma0, b, p.volvol * s, s, p.rho
    if isinstance(p, LogSvParams):
        s = p.sigma0 * np.exp(5 * u)
        nu = np.hypot(p.beta, p.volvol)
        b = (p.theta - s) * (p.kappa1 + p.kappa2 * s)
        return s, p.sigma0, b, nu * s, s, p.beta / nu
    if isinstance(p, GarchDiffusionParams):
        v = p.v0 * np.exp(5.5 * u)
        return v, p.v0, p.kappa * (p.theta - v), p.volvol * v, np.sqrt(v), p.rho
    if isinstance(p, ThreeHalvesParams):
        x = np.exp(7 * u) / p.v0
        b = p.c + p.volvol**2 - p.a * x
        return x, 1 / p.v0, b, -p.volvol * np.sqrt(x), 1 / np.sqrt(x), p.rho
    raise TypeError("no PDE fixture")


@njit
def _evolve(lower, diagonal, upper, steps):
    """Crank–Nicolson with two implicit half-steps and one tridiagonal LU."""
    n = len(diagonal)
    f = np.ones(n, dtype=np.complex128)
    rhs = np.empty_like(f)
    inverse = np.empty_like(f)
    ratio = np.empty_like(f)
    inverse[0] = 1 / (1 - diagonal[0])
    ratio[0] = upper[0] * inverse[0]
    for i in range(1, n):
        inverse[i] = 1 / (1 - diagonal[i] - lower[i] * ratio[i - 1])
        ratio[i] = upper[i] * inverse[i]
    for j in range(steps + 1):
        if j < 2:
            rhs[:] = f
        else:
            for i in range(n):
                rhs[i] = (1 + diagonal[i]) * f[i]
                if i > 0:
                    rhs[i] += lower[i] * f[i - 1]
                if i + 1 < n:
                    rhs[i] += upper[i] * f[i + 1]
        f[0] = rhs[0] * inverse[0]
        for i in range(1, n):
            f[i] = (rhs[i] + lower[i] * f[i - 1]) * inverse[i]
        for i in range(n - 2, -1, -1):
            f[i] += ratio[i] * f[i + 1]
    return f


def finite_difference(p, t, phi, n, steps):
    """Solve the Fourier-reduced PDE on a nonuniform physical mesh."""
    x, x0, drift, diffusion, s, rho = _mesh(p, n)
    left, right = np.diff(x)[:-1], np.diff(x)[1:]
    dt = 0.5 * t / steps
    values = np.empty_like(phi)
    for j, z in enumerate(phi):
        b = drift - z * rho * diffusion * s
        lo, hi = np.zeros_like(b), np.zeros_like(b)
        lo[1:-1] = (diffusion[1:-1]**2 - right * b[1:-1]) / (left * (left + right))
        hi[1:-1] = (diffusion[1:-1]**2 + left * b[1:-1]) / (right * (left + right))
        # Reflect at remote ends, retain the limiting drift equation at v=0.
        lo[-1] = (diffusion[-1] / right[-1])**2
        hi[0] = b[0] / left[0] if x[0] == 0 else (diffusion[0] / left[0])**2
        diag = 0.5 * z * (z + 1) * s**2 - lo - hi
        f = _evolve(dt * lo, dt * diag, dt * hi, steps)
        values[j] = np.interp(x0, x, f)
    return values


def reference_prices(p, n=800, steps=256, order=28, exact=False):
    """Fixed Gauss–Legendre panels for a half-year put and two calls, F=1."""
    nodes, weights = roots_legendre(order)
    edges = np.array([0, 1, 4, 16, 64, 256, 1024])
    half = np.diff(edges)[:, None] / 2
    u = (edges[:-1, None] + half * (1 + nodes)).ravel()
    phi = -0.5 + 1j * u
    f = analytical(p, 0.5, phi) if exact else finite_difference(p, 0.5, phi, n, steps)
    k = np.array([0.9, 1.0, 1.1])
    phase = np.exp(1j * np.outer(np.log(k), u))
    integral = (phase @ (f * (half * weights).ravel() / (0.25 + u**2))).real / np.pi
    return 0.98 * (np.minimum(1.0, k) - np.sqrt(k) * integral)
