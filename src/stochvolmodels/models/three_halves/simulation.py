"""Simulate reciprocal volatility under the money-market measure.

The internal state Y = 1/sqrt(V) has drift (4 c + 3 volvol²)/(8 Y) - a Y/2
and Brownian loading -volvol/2. Use the positive root for the implicit
drift step. The minus sign reverses the factor shock while the return
keeps its original orientation. Near zero Y corresponds to large variance.

With zero noise the step follows deterministic reciprocal variance.
Otherwise check both the time step and sampling uncertainty in the tails.
"""

import numpy as np
from numba import njit

from stochvolmodels.models._simulation import Dynamics, _positive_return, deterministic_step
from stochvolmodels.models.three_halves.factor import deterministic_variance
from .params import ThreeHalvesParams


@njit(cache=False)
def _positive_root(linear, leading, constant):
    """Solve leading*y² - linear*y - constant = 0 without subtracting nearby values."""
    disc = np.hypot(linear, 2*np.sqrt(leading*constant))
    if linear < 0:
        return constant/(0.5*disc - 0.5*linear)
    return (0.5*linear + 0.5*disc)/leading


@njit(cache=False)
def _step(y, z, u, h, leading, constant, scale, rho):
    """The inverse square root reverses the factor shock, preserving the spot shock."""
    end = np.empty_like(y)
    dx = np.empty_like(y)
    b = np.empty_like(y)
    area = np.empty_like(y)
    for j in range(y.size):
        end[j] = _positive_root(y[j]-scale*z[j], leading, constant)
        if not (np.isfinite(end[j]) and end[j] > 0 and np.isfinite(y[j]) and y[j] > 0):
            raise FloatingPointError("invalid reciprocal root", j)
        dx[j], b[j], area[j] = _positive_return(1/y[j], 1/end[j], h, rho, z[j])
        if u is not None:
            dx[j] += np.sqrt(b[j])*u[j]
        if not (np.isfinite(dx[j]) and np.isfinite(area[j])):
            raise FloatingPointError("invalid three-halves return or area", j)
    return end, dx, b, area


def dynamics(p: ThreeHalvesParams) -> Dynamics:
    """Bind the family transition for the shared Monte Carlo driver.

    Parameters
    ----------
    p : ThreeHalvesParams
        Validated money-market parameters with time measured in years.

    Returns
    -------
    Dynamics
        Positive reciprocal-volatility transition with spot loading 1/Y.
    """
    def levels(state):
        """Return variance and volatility in the original asset coordinates."""
        sigma = 1/state
        return sigma*sigma, sigma

    def prepare(start, h, count):
        """Precompute coefficients or the exact zero-noise reciprocal variance."""
        if p.volvol == 0:
            times = start + h*np.arange(count+1)
            inv = np.exp(-p.a*times)/p.v0 - (p.c/p.a)*np.expm1(-p.a*times)
            return deterministic_step(times, np.sqrt(inv), deterministic_variance(p, times))
        leading = 1 + 0.5*h*p.a
        constant = h*(4*p.c+3*p.volvol**2)/8
        scale = 0.5*p.volvol*np.sqrt(h)

        def step(state, z, u, index):
            """Advance the reciprocal square root and the joint log return."""
            try:
                return _step(state, z, u, h, leading, constant, scale, p.rho)
            except FloatingPointError as exc:
                raise FloatingPointError(
                    f"three-halves {exc.args[0]}, interval start={start}, step={index}, "
                    f"dt={h}, path={exc.args[1]}, params={p!r}"
                ) from exc

        return step

    return Dynamics("three_halves_sqrt_inverse_bem_trapezoidal_qvar_v1",
                    1/np.sqrt(p.v0), levels, prepare)
