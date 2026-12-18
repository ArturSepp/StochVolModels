"""Chebyshev collocation for the one-factor log forward return transform.

Use chebyshev_transform for E[exp(-phi X)] under the money-market
measure. It returns raw complex values before payoff inversion or
discounting. Use OneFactorSVPricer for European prices and calibration.

For a stochastic factor the backward equation is discretised in the
family's state coordinate. Heston keeps zero and continues linearly at
the variance cap. The OU models have zero slope at the remote ends.
LogSV and the two log-variance models extrapolate in the physical level
at the low end and its reciprocal at the high end.

Check the degree and domain together. A wider interval at fixed degree
can reduce local resolution. The deterministic branch uses integrated
variance directly. Time is in years and all volatilities are decimals.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import expm

from stochvolmodels.models._factor import Boundary
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.one_factor import (
    OneFactorParams, deterministic_variance, factor_spec, factor_width,
)


@dataclass(frozen=True)
class ChebyshevGrid:
    """Specify the state grid independently of Fourier quadrature.

    Parameters
    ----------
    degree : int
        Even polynomial degree of at least eight, with degree + 1 initial nodes.
    width : float, optional
        Positive upper variance for Heston, strictly above v0, or a half-width
        in the other factor coordinates. Omit for a family-specific estimate.
    """

    degree: int = 80
    width: float | None = None

    def __post_init__(self) -> None:
        if (not isinstance(self.degree, (int, np.integer)) or self.degree < 8
                or self.degree % 2):
            raise ValueError(f"degree must be an even integer >= 8, got {self.degree!r}")
        if self.width is not None and (not np.isfinite(self.width) or self.width <= 0):
            raise ValueError(f"width must be finite and positive, got {self.width!r}")


@lru_cache(maxsize=16)
def _basis(
    n: int, width: float, ratio: float, log_state: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Differentiate in physical coordinates and eliminate remote Neumann rows."""
    z = np.cos(np.arange(n + 1) * np.pi / n)
    z[n // 2] = 0.0
    w = (-1.0)**np.arange(n + 1)
    w[[0, -1]] *= 0.5
    d = (w[None, :] / w[:, None]) / (z[:, None] - z[None, :] + np.eye(n + 1))
    d -= np.diag(d.sum(axis=1))
    if ratio:
        # Rational map z = 2 (1 + ratio) v / (v + scale) - 1.
        scale = ratio * width
        y = scale * (1 + z) / (1 - z + 2 * ratio)
        dz = 2 * (1 + ratio) * scale / (scale + y)**2
        d2 = dz[:, None]**2 * (d @ d) - (2 * dz / (scale + y))[:, None] * d
        d = dz[:, None] * d
        # Retain v=0. Its limiting equation is F_t = kappa theta F_v.
        # At the cap continue linearly in v to allow a nonzero slope.
        d2[0] = 0
        return y, d, d2, z, w, np.eye(n + 1)
    else:
        y = width * z
        d = d / width
        d2 = d @ d
        if log_state:
            # Allow a nonzero slope at the truncation. Extrapolate linearly
            # in the physical level at the low end and its reciprocal at
            # the high end. In log coordinates F_yy = +/- F_y there.
            d2[-1] = d[-1]
            d2[0] = -d[0]
            return y, d, d2, z, w, np.eye(n + 1)
        active = slice(1, -1)
        ends = [0, n]
    extend = np.eye(n + 1)[:, active]
    extend[ends] = -np.linalg.solve(d[ends][:, ends], d[ends, active])
    return y[active], d[active] @ extend, d2[active] @ extend, z, w, extend


def _operator(
    p: OneFactorParams, degree: int, width: float, ratio: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the phi-independent operator and the two transform loadings."""
    spec = factor_spec(p)
    log_state = spec.boundary is Boundary.LOG_LEVEL
    y, d1, d2, z, w, extend = _basis(degree, width, ratio, log_state)
    x = spec.initial_state(p)
    if ratio:
        x = 2 * (1 + ratio) * x / (ratio * width + x) - 1.0
    nearest = np.argmin(abs(x - z))
    if abs(x - z[nearest]) < 1e-14:
        row = extend[nearest]
    else:
        weights = w / (x - z)
        row = (weights / weights.sum()) @ extend
    b, a, cov, var = spec.factor_coefficients(p, y)
    return b[:, None] * d1 + 0.5 * a[:, None] * d2, cov[:, None] * d1, var, row


def _action(matrices: np.ndarray, row: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Project exp(t A) 1, reusing one decomposition per frequency across times."""
    count, n, _ = matrices.shape
    values = np.empty((times.size, count), dtype=complex)
    try:
        ev, u = np.linalg.eig(matrices)
        with np.errstate(over="ignore", invalid="ignore"):
            coef = (row @ u) * np.linalg.solve(u, np.ones((count, n, 1)))[:, :, 0]
            values[:] = (np.exp(times[:, None, None] * ev) * coef).sum(axis=2)
            safe = ((abs(coef.sum(axis=1) - 1) <= 1e-9) & (abs(coef).sum(axis=1) <= 1e5)
                    & (ev.real.max(axis=1) <= 1e-8) & (abs(values).max(axis=0) <= 1 + 1e-8))
    except np.linalg.LinAlgError:
        safe = np.zeros(count, dtype=bool)
    # At a defective or ill-conditioned eigensystem use scaling and squaring
    # on exactly the same generator, without clipping a mode or a price.
    for j in np.flatnonzero(~safe):
        for i, t in enumerate(times):
            values[i, j] = row @ expm(t * matrices[j]).sum(axis=1)
    if not np.isfinite(values).all() or np.max(abs(values)) > 1 + 1e-8:
        raise FloatingPointError("transform exceeds the martingale bound, refine the state grid")
    return values


def _bands(
    p: OneFactorParams, degree: int, width: float, frequencies: np.ndarray
) -> Iterator[tuple[np.ndarray | slice, float, float]]:
    """Group frequencies sharing a state grid. The low-frequency grid is the default."""
    if isinstance(p, HestonParams):
        # The variance layer narrows with frequency. Bound the inverse
        # length by its deterministic-variance limit for small volvol.
        inverse = np.minimum(frequencies / p.volvol, (1 + frequencies**2) / (2 * p.kappa))
        layers = np.maximum(1.0, width * inverse / (4 * degree))
        ratios = 0.25 * np.exp2(-np.ceil(np.log2(layers)))
        for ratio in np.unique(ratios):
            yield ratios == ratio, width, ratio
    elif isinstance(p, GaussianVolParams):
        # The high-frequency quadratic potential localises near Y=0 on
        # scale sqrt(volvol/u). Include both zero and the initial loading,
        # allowing for the mean drift over time 1/(volvol*u).
        band = np.exp2(np.floor(np.log2(np.maximum(1.0, frequencies))))
        span = (abs(p.sigma0) + 8 * np.sqrt(p.volvol / band)
                + 2 * p.kappa * abs(p.theta) / (p.volvol * band))
        widths = width * np.minimum(1, span / factor_width(p))
        for bound in np.unique(widths):
            yield widths == bound, bound, 0.0
    else:
        yield slice(None), width, 0.0


def chebyshev_transform(params: OneFactorParams, ttms: np.ndarray, phi_grid: np.ndarray,
                        *, grid: ChebyshevGrid = ChebyshevGrid()) -> np.ndarray:
    """Solve the backward equation for E[exp(-phi X_t)] at a fixed degree.

    Parameters
    ----------
    params : OneFactorParams
        Time-homogeneous pricing parameters. Use kappa2=0 explicitly for
        linear LogSV. The default LogSvParams specification is quadratic.
    ttms : np.ndarray
        Nonnegative maturities in years.
    phi_grid : np.ndarray
        Frequencies with -1 <= Re(phi) <= 0. X is the log forward return.
    grid : ChebyshevGrid
        Spatial grid. Compare larger degrees and domains to assess truncation.

    Returns
    -------
    np.ndarray
        Raw complex transforms with shape (len(ttms), len(phi_grid)).
        At zero maturity or either phi = 0 or phi = -1 the value is one.

    Notes
    -----
    Starting from F(0,y) = 1, the generator is L_y - phi Cov(dX,dY)/dt d_y
    + phi (phi+1) s²/2. Collocation expands F directly. The matrix evolution
    requires no time stepping. One degree is used, with frequency-dependent
    Heston node spacing and Gaussian domain width.
    """
    width = factor_width(params)
    if grid.width is not None:
        width = grid.width
    if isinstance(params, HestonParams) and params.v0 >= width:
        raise ValueError(f"Heston variance upper bound {width!r} must exceed v0={params.v0!r}")
    t = np.asarray(ttms)
    phi = np.asarray(phi_grid, dtype=complex)
    if (t.ndim != 1 or not t.size or t.dtype.kind not in "fiu"
            or not np.isfinite(t).all() or np.any(t < 0)):
        raise ValueError(f"require a vector of finite nonnegative maturities, got {t!r}")
    if (phi.ndim != 1 or not phi.size or not np.isfinite(phi).all()
            or np.any((phi.real < -1) | (phi.real > 0))):
        raise ValueError(f"require frequencies in the strip -1 <= Re(phi) <= 0, got {phi!r}")
    values = np.ones((t.size, phi.size), dtype=complex)
    active = np.flatnonzero((phi != 0) & (phi != -1))
    positive = t > 0
    if not active.size or not positive.any():
        return values
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        integrated = deterministic_variance(params, t)
        if integrated is not None:
            return np.exp(0.5 * integrated[:, None] * (phi * (1 + phi)))
        for mask, bound, ratio in _bands(params, grid.degree, width, abs(phi[active].imag)):
            group = active[mask]
            base, cross, var, row = _operator(params, grid.degree, bound, ratio)
            diag = np.arange(var.size)
            for start in range(0, group.size, 32):
                idx = group[start:start + 32]
                f = phi[idx]
                matrices = base - f[:, None, None] * cross
                matrices[:, diag, diag] += (0.5 * f * (1 + f))[:, None] * var
                values[np.ix_(positive, idx)] = _action(matrices, row, t[positive])
    return values
