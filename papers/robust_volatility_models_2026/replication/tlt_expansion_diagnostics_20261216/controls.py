"""Separate Fourier cutoff effects from local approximation error.

Also test the same log-transform Taylor idea in log volatility. All comparisons
use the saved PDE parameters. These are experimental diagnostics only.
"""
from __future__ import annotations

from enum import Enum

import numpy as np
import pandas as pd
from numba import njit
from scipy.integrate import solve_ivp

from stochvolmodels.utils.mgf_pricer import (
    get_phi_grid, vanilla_slice_pricer_with_mgf_grid,
)

from .diagnose import HERE, gaussian_grid, metrics, pilot, prices
from .spectral import transform
from .stress import LABELS, load, vector


@njit(cache=False)
def log_rhs(flat, drift, source, var):
    """Project G_t = a G_y + v/2 (G_yy + G_y^2) + h at y=log(sigma/sigma0)=0."""
    m, n = source.shape
    a = flat.reshape((m, n))
    rhs = source.copy()
    for i in range(m):
        for j in range(1, n):
            for k in range(n-j+1):
                rhs[i, j+k-1] += j*a[i, j]*drift[i, k]
            if j >= 2:
                rhs[i, j-2] += .5*var*j*(j-1)*a[i, j]
            for k in range(1, min(n, n-j+2)):
                rhs[i, j+k-2] += .5*var*j*k*a[i, j]*a[i, k]
    return rhs.ravel()


def log_local(p, ttms, phi, degree):
    """Taylor-expand the tilted log-volatility drift and source to the same order."""
    s = p.sigma0
    v = p.beta**2+p.volvol**2
    k = np.arange(degree+1)
    fact = np.cumprod(np.maximum(1, k))
    a = (p.kappa1*p.theta/s*(-1.)**k-s*(p.kappa2+phi[:, None]*p.beta))/fact
    a[:, 0] += p.kappa2*p.theta-p.kappa1-.5*v
    h = (.5*s*s*phi*(phi+1))[:, None]*(2.**k/fact)

    def stop(t, x):
        return 1e8-np.max(abs(x))

    stop.terminal = True
    sol = solve_ivp(
        lambda t, x: log_rhs(x, a, h, v), (0., ttms[-1]), np.zeros(h.size, complex),
        method="DOP853", t_eval=ttms, rtol=1e-10, atol=1e-13, events=stop,
    )
    if len(sol.t) < len(ttms) or not sol.success:
        raise ArithmeticError(f"Stopped after {len(sol.t)} expiries. {sol.message}")
    with np.errstate(over="raise", invalid="raise"):
        return np.exp(sol.y[::degree+1, :].T)


def replay(s, p, direct):
    """Run the unchanged historical quadrature on well-resolved transform values."""
    records = []
    c = s.chain
    settings = pilot.fourier_settings(c)
    phi = get_phi_grid(max_phi=settings["max_phi"], vol_scaler=settings["vol_scaler"])
    fs = np.hstack([
        transform(p, c.ttms, block, degree=64, width=4.)[0]
        for block in np.array_split(phi, 12)
    ])
    assert np.isfinite(fs).all() and np.max(abs(fs)) < 1+1e-8
    px = [
        vanilla_slice_pricer_with_mgf_grid(
            np.log(f), phi, 1., c.strikes_ttms[i], c.optiontypes_ttms[i], c.discfactors[i],
        )
        for i, f in enumerate(fs)
    ]
    r, _ = metrics(s, px, direct["final"])
    records.append(dict(market=s.case.label, test="legacy_grid", cutoff=phi[-1].imag, **r))
    z, w = gaussian_grid(64, 1600.)
    fs, _ = transform(p, c.ttms, z, degree=64, width=4.)
    r, _ = metrics(s, prices(s, p, z, w, fs), direct["final"])
    records.append(dict(market=s.case.label, test="wide_grid", cutoff=1600., **r))
    for degree in (2, 4, 6, 8):
        row = dict(market=s.case.label, test=f"log_local_{degree}", cutoff=1600.)
        try:
            vals = log_local(p, c.ttms, z, degree)
            row["max_modulus"] = abs(vals).max()
            px = prices(s, p, z, w, vals)
            r, _ = metrics(s, px, direct["final"])
            row.update(r)
        except (ArithmeticError, ValueError) as exc:
            row["error"] = str(exc)
        records.append(row)
    return records


class Locals(Enum):
    CONTROLS = 1


def run_local(local: Locals = Locals.CONTROLS):
    """Save the inversion controls and local log-volatility results."""
    rows = []
    if local is Locals.CONTROLS:
        for label in LABELS:
            s, direct = load(label)
            p = pilot.parameters(s, "LogSV", vector(direct))
            rows.extend(replay(s, p, direct))
        table = pd.DataFrame(rows)
        table.to_csv(HERE / "extra_checks.csv", index=False)
        print(table.to_string(index=False))


if __name__ == '__main__':
    run_local(local=Locals.CONTROLS)

