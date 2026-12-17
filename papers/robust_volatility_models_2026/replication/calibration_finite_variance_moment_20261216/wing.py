"""Damped inversion for the last call of the 12- and 30-day SPXW GARCH slices.

At the constrained optimum these premiums can be below 1e-12 per forward.
The usual Lewis integral can lose the entire time value in subtraction.
Work on a finite log-variance interval with an exponential damping shift.
This is a bounded-state calculation. It makes no assumption that the
untruncated stock admits a global moment of the damping order. Compare to
wider domains, other shifts and the independent tridiagonal PDE.
"""

import numpy as np
from scipy.special import roots_legendre

from stochvolmodels.pricers.chebyshev_pricer import _basis
from stochvolmodels.tests._chebyshev_references import _evolve
from ..calibration_seven_chebyshev_20261216 import fit as base


def contour(tilt, order):
    """Quadrature for E[exp(q X)] K^(1-q)/(q(q-1)) on the truncated state."""
    edges = np.array([0., 64., 128., 256., 512., 768., 1024., 1536., 2048., 3072.])
    nodes, weights = roots_legendre(order)
    half = np.diff(edges)[:, None]/2
    q = tilt+1j*(edges[:-1, None]+half*(1+nodes)).ravel()
    return q, (half*weights).ravel()/np.pi


def spectral(p, times, k, n, width, tilt, order):
    """Collocate the damped transform and jointly evolve the two expiries.

    Write F = exp(tilt*g) U with g' = -rho sqrt(V)/nu in log variance.
    This cancels the real part of the mixed derivative in the transformed
    generator. At the initial state g=0. The starting function is exp(-tilt*g).
    """
    q, weights = contour(tilt, order)
    nu = p.volvol
    y, d1, d2, *_ = _basis(n, width, 0., True)
    v = p.v0*np.exp(y)
    sigma = np.sqrt(v)
    b = p.kappa*(p.theta/v-1)-.5*nu**2
    cov = p.rho*nu*sigma
    gp = -p.rho*sigma/nu
    g = -2*p.rho*(sigma-np.sqrt(p.v0))/nu
    init = np.exp(-tilt*g)
    potential = (.5*q*(q-1)-(q*tilt-.5*tilt**2)*p.rho**2)[:, None]*v
    potential += tilt*gp*(b+.25*nu**2)
    generator = .5*nu**2*d2+b[:, None]*d1
    vals = []
    j = np.arange(n+1)
    with np.errstate(over="raise", invalid="raise"):
        for i in range(0, len(q), 32):
            batch = generator+1j*q.imag[i:i+32, None, None]*cov[:, None]*d1
            batch[:, j, j] += potential[i:i+32]
            ev, u = np.linalg.eig(batch)
            rhs = np.broadcast_to(init[None, :, None], (len(batch), n+1, 1))
            co = u[:, n//2, :]*np.linalg.solve(u, rhs)[:, :, 0]
            vals.append((np.exp(times[:, None, None]*ev)*co).sum(axis=2))
        integrand = np.exp((1-q)*np.log(k[:, None]))*np.concatenate(vals, axis=1)/(q*(q-1))
    return integrand.real@weights


def direct(p, t, k, n, steps):
    """Independent finite differences in log variance without the substitution for U."""
    q, weights = contour(95., 28)
    width = 4.
    y = np.linspace(-width, width, n+1)
    v = p.v0*np.exp(y)
    h = 2*width/n
    mu = p.kappa*(p.theta/v-1)-.5*p.volvol**2
    vals = np.empty_like(q)
    dt = t/(2*steps)
    for j, z in enumerate(q):
        dx = (mu+z*p.rho*p.volvol*np.sqrt(v))/(2*h)
        lo = .5*(p.volvol/h)**2-dx
        hi = .5*(p.volvol/h)**2+dx
        lo[0], hi[0] = 0., (p.volvol/h)**2
        lo[-1], hi[-1] = (p.volvol/h)**2, 0.
        d = .5*z*(z-1)*v-lo-hi
        vals[j] = _evolve(dt*lo, dt*d, dt*hi, steps)[n//2]
    return (np.exp((1-q)*np.log(k))*vals/(q*(q-1))).real@weights


def damped_calls(chain, p, px, method):
    """Use a predetermined rule for the two far calls. Keep all original quotes."""
    k = np.array([chain.strikes_ttms[i][-1] for i in range(2)])
    np.testing.assert_allclose(k, [8200/7579.355893007591, 8600/7593.868060471643])
    assert all(chain.optiontypes_ttms[i][-1] == "C" for i in range(2))
    times = chain.ttms[:2]
    if method == "pde":
        values = []
        for t, strike in zip(times, k, strict=True):
            coarse = direct(p, t, strike, 1500, 225)
            fine = direct(p, t, strike, 3000, 450)
            values.append((4*fine-coarse)/3)
    else:
        config = {"search": (80, 2.5, 105., 20), "check": (100, 2.9, 110., 26),
                  "final": (128, 3.7, 135., 32)}
        values = spectral(p, times, k, *config[method])
    for i, price in enumerate(values):
        px[i][-1] = chain.discfactors[i]*price


class WingObjective(base.Objective):
    """Use the damped inversion inside least squares for the same two calls."""

    def evaluate(self, x):
        p = base.params(self.s, self.name, x)
        c = self.s.chain
        f = base.chebyshev_transform(p, c.ttms, self.phi,
                                     grid=base.ChebyshevGrid(self.n, self.width))
        px = [d*(b-(a@g).real) for d, b, a, g in zip(
            c.discfactors, self.black, self.rows, f-self.control, strict=True)]
        damped_calls(c, p, px, "search")
        return base.invert(c, px)
