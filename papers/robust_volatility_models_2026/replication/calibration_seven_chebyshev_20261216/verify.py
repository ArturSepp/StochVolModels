"""Price the fitted points independently of the collocation solver.

For three models use the analytical fixture. For the remaining four, solve
the Fourier PDE on two meshes in the original physical state. Use independent
Gauss–Legendre inversion with a Black control variate. The independent checks
never enter least squares or replace any fitted quote.
"""

from concurrent.futures import ProcessPoolExecutor
from enum import Enum, auto
from time import perf_counter

import numpy as np

from stochvolmodels.tests._chebyshev_references import analytical, _evolve
from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification.fourier import (
    calls_from_transform,
)
from .fit import (HERE, LABELS, MODELS, check_shape, invert, load, nodes, params, path,
                  pilot, save)


def pde(p, name, t, phi, n, steps):
    """Finite differences in volatility or variance with implicit startup."""
    garch = name == "GARCH"
    initial = p.v0 if garch else p.sigma0
    a, b = (-6, 14) if garch else (-7, 8)
    x = initial*np.exp(np.linspace(a, b, n+1))
    if name == "ExpOU":
        drift = x*(p.kappa*(p.m-np.log(x)) + .5*p.volvol**2)
        nu, rho = p.volvol, p.rho
    elif garch:
        drift = p.kappa*(p.theta-x)
        nu, rho = p.volvol, p.rho
    else:
        drift = (p.theta-x)*(p.kappa1+p.kappa2*x)
        nu = np.hypot(p.beta, p.volvol)
        rho = p.beta/nu
    s = np.sqrt(x) if garch else x
    diffusion = nu*x
    left, right = np.diff(x)[:-1], np.diff(x)[1:]
    dt = .5*t/steps
    f = np.empty_like(phi)
    for j, z in enumerate(phi):
        mu = drift-z*rho*diffusion*s
        lo, hi = np.zeros_like(mu), np.zeros_like(mu)
        lo[1:-1] = (diffusion[1:-1]**2-right*mu[1:-1])/(left*(left+right))
        hi[1:-1] = (diffusion[1:-1]**2+left*mu[1:-1])/(right*(left+right))
        # Upwind only where central drift would produce a negative real rate.
        correction = np.maximum.reduce([np.zeros_like(left), -lo[1:-1].real*left,
                                        -hi[1:-1].real*right])
        lo[1:-1] += correction/left
        hi[1:-1] += correction/right
        hi[0] = (diffusion[0]/left[0])**2
        lo[-1] = (diffusion[-1]/right[-1])**2
        diag = .5*z*(z+1)*s*s-lo-hi
        values = _evolve(dt*lo, dt*diag, dt*hi, steps)
        f[j] = np.interp(initial, x, values)
    return f


def price(s, p, name, mesh=None):
    """Composite panels for the independent inversion."""
    z, w = nodes(48 if mesh else 72)
    weights = w*np.pi*(z.imag**2+.25)
    px = []
    c = s.chain
    for t, k, kind, d in zip(c.ttms, c.strikes_ttms, c.optiontypes_ttms, c.discfactors):
        f = analytical(p, t, z) if mesh is None else pde(p, name, t, z, *mesh)
        call = calls_from_transform(f, z, weights, t, .2, k)
        px.append(d*np.where(kind == "C", call, call+k-1))
    return px


def verify(label, name):
    record = pilot.read(path(label, name))
    out = HERE / ("verify_"+path(label, name).name)
    if out.exists():
        old = pilot.read(out)
        if old["x"] == record["x"] and old["digest"] == pilot.digest(path(label, name)):
            return
    s, _ = load(label)
    assert record["input_hashes"] == s.hashes
    p = params(s, name, record["x"])
    t = perf_counter()
    data = dict(market=label, model=name, x=record["x"], digest=pilot.digest(path(label, name)))
    if name in ("Heston", "Gaussian", "ThreeHalves"):
        px = price(s, p, name)
        data["method"] = "Analytical"
    else:
        coarse = price(s, p, name, (900, 144))
        fine = price(s, p, name, (1800, 288))
        px = [(4*y-x)/3 for x, y in zip(coarse, fine, strict=True)]
        data.update(method="PDE", max_refinement_pp=float(
            100*np.max(abs(invert(s.chain, fine)-invert(s.chain, coarse)))))
    check_shape(s, px)
    iv = invert(s.chain, px)
    gap = 100*(iv-pilot.flat(record["final"]["ivols"]))
    data.update(pilot.score(s, iv), seconds=perf_counter()-t,
                max_gap_pp=float(np.max(abs(gap))), rms_gap_pp=float(np.mean(gap**2)**.5))
    save(out, data)
    print(label, name, data["method"], data["rmse_pp"], data["max_gap_pp"], flush=True)


def verify_cap(cap):
    src = HERE / f"cap_{cap}.json"
    out = HERE / f"verify_cap_{cap}.json"
    if out.exists() and pilot.read(out)["digest"] == pilot.digest(src):
        return
    r = pilot.read(src)
    s, _ = load("SPXW")
    p = params(s, "GARCH", r["run"]["x"])
    a = price(s, p, "GARCH", (900, 144))
    b = price(s, p, "GARCH", (1800, 288))
    px = [(4*y-x)/3 for x, y in zip(a, b, strict=True)]
    check_shape(s, px)
    iv = invert(s.chain, px)
    gap = float(100*np.max(abs(iv-pilot.flat(r["ivols"]))))
    print("SPXW cap", cap, "PDE gap", gap, flush=True)
    save(out, dict(digest=pilot.digest(src), max_gap_pp=gap, **pilot.score(s, iv)))


class Locals(Enum):
    ALL = auto()


def run_local(local: Locals = Locals.ALL):
    if local != Locals.ALL:
        raise ValueError(local)
    order = ("Linear", "ExpOU", "Quadratic", "GARCH", "Heston", "Gaussian", "ThreeHalves")
    assert set(order) == set(MODELS)
    with ProcessPoolExecutor(max_workers=7) as pool:
        jobs = [pool.submit(verify, label, name) for name in order for label in LABELS]
        jobs += [pool.submit(verify_cap, cap) for cap in (10, 16)]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    run_local(local=Locals.ALL)
