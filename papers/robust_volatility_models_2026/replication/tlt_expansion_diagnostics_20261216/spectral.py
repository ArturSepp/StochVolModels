"""Experimental Chebyshev expansion of the LogSV return transform on log volatility.

For the flat-backbone MMA case of the published Eq. (4.6), expand the transform
itself on x=log(sigma/sigma0)/width. Project at Chebyshev extrema with zero
endpoint derivatives. Constant generator coefficients in time permit a single
matrix exponential action at all requested maturities per frequency. This is a
spectral solution of the reduced PDE, distinct from the quartic log ansatz.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=12)
def _basis(degree: int, width: float):
    """Return the interior nodes and two spectral derivatives with Neumann ends."""
    if degree < 8 or degree % 2 or not 0 < width < 20:
        raise ValueError("Use an even degree >= 8 and half-width between 0 and 20.")
    z = np.cos(np.arange(degree+1)*np.pi/degree)
    z[degree//2] = 0.
    b = (-1.)**np.arange(degree+1)
    b[[0, -1]] *= .5
    d = (b[None, :]/b[:, None])/(z[:, None]-z[None, :]+np.eye(degree+1))
    d -= np.diag(d.sum(axis=1))
    d /= width
    ext = np.eye(degree+1)[:, 1:-1]
    ext[[0, -1]] = -np.linalg.solve(d[[0, -1]][:, [0, -1]], d[[0, -1], 1:-1])
    return np.exp(width*z[1:-1]), d[1:-1] @ ext, (d @ d)[1:-1] @ ext


def transform(p, ttms, phi, degree=48, width=4.):
    """Return the Lewis transforms at sigma0 plus numerical diagnostics.

    Limited to strictly positive sigma0, theta and diffusion, no term structure,
    H=1/2, and the return-only money-market transform. No log, exponent clipping,
    or replacement of failed nodes. Monitor spectral growth and cancellation.
    """
    t = np.asarray(ttms, float)
    z = np.asarray(phi, complex)
    if (p.vol_backbone is not None or p.H != .5
            or min(p.theta, p.sigma0, p.volvol) <= 0
            or min(p.kappa1, p.kappa2) < 0 or p.kappa2 < p.beta
            or not np.isfinite([p.kappa1, p.kappa2, p.theta, p.sigma0, p.volvol, p.beta]).all()
            or t.ndim != 1 or not len(t) or not np.isfinite(t).all() or min(t) < 0
            or z.ndim != 1 or not len(z) or not np.isfinite(z).all()
            or not np.all(z.real == -.5)):
        raise ValueError("Unsupported parameters, maturities or contour")
    scales, d1, d2 = _basis(degree, width)
    sig = p.sigma0 * scales
    v = p.beta**2 + p.volvol**2
    drift = (p.kappa1 + p.kappa2*sig)*(p.theta/sig - 1.) - .5*v
    mat = .5*v*d2 + (drift - z[:, None]*p.beta*sig)[:, :, None]*d1
    diag = np.arange(len(sig))
    mat[:, diag, diag] += .5*(z*(z+1))[:, None] * sig**2
    # With even degree, the centre of the interval is one interior node.
    ev, u = np.linalg.eig(mat)
    basis = np.linalg.solve(u, np.ones((len(z), len(sig), 1)))[:, :, 0]
    coef = u[:, degree//2-1, :]*basis
    with np.errstate(invalid="raise", over="raise"):
        f = (np.exp(t[:, None, None]*ev)*coef).sum(axis=2)
    stats = {
        "max_modulus": float(np.max(abs(f))),
        "peak_real_eigenvalue": float(np.max(ev.real)),
        "max_sum_abs_weights": float(np.max(np.sum(abs(coef), axis=1))),
        "initial_residual": float(np.max(abs(np.sum(coef, axis=1)-1.))),
    }
    if not np.all(np.isfinite(f)) or not np.all(np.isfinite(list(stats.values()))):
        raise FloatingPointError("Nonfinite spectral action")
    return f, stats

