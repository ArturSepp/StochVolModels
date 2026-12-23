"""Calibrate the four LogSV coordinates using only Chebyshev transform valuations.

Both starts use fixed grids inside each least-squares call. A short initial
stage resolves small time values in the low-diffusion starting vectors. No
PDE price, fitted vector, or fallback drives the optimisation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from enum import Enum
from time import perf_counter

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

from ..tlt_expansion_diagnostics_20261216.diagnose import gaussian_grid, prices
from ..tlt_expansion_diagnostics_20261216.spectral import _basis, transform
from .benchmarks import (
    BOUNDS, LABELS, MODEL, SOLVER, load, metadata, output, pde, pilot, save, select,
)


@dataclass(frozen=True)
class Basis:
    degree: int
    width: float
    order: int = 64
    cutoff: float = 1600.


INITIAL = Basis(64, 2.5, 32, 800.)
SEARCH = Basis(56, 4., 32, 800.)
REFINE = Basis(80, 4.5, 48, 1200.)
FINAL = Basis(96, 4.5)
WIDE = Basis(128, 5.)
FOURIER = Basis(96, 4.5, 96, 2400.)


def linear_transform(p, ttms, phi, degree, width):
    """Evaluate the Chebyshev matrix exponential, guarding ill-conditioned eigenvectors.

    Reuse the prototype if the initial-value residual is small. For poorly
    conditioned decompositions use the same matrix directly at affected nodes.
    This retains the degree, boundary conditions and quadrature throughout.
    """
    values, stats = transform(p, ttms, phi, degree, width)
    stats["eigen_residual"] = stats["initial_residual"]
    stats["direct_nodes"] = 0
    if stats["initial_residual"] <= 1e-9:
        return values, stats
    scales, d1, d2 = _basis(degree, width)
    sig = p.sigma0*scales
    v = p.beta**2+p.volvol**2
    drift = (p.kappa1+p.kappa2*sig)*(p.theta/sig-1)-.5*v
    a = .5*v*d2 + (drift-phi[:, None]*p.beta*sig)[:, :, None]*d1
    j = np.arange(len(sig))
    a[:, j, j] += .5*(phi*(phi+1))[:, None]*sig**2
    _, u = np.linalg.eig(a)
    weights = u[:, degree//2-1, :]*np.linalg.solve(
        u, np.ones((len(phi), len(sig), 1))
    )[:, :, 0]
    residual = abs(weights.sum(axis=1)-1)
    bad = residual > 1e-9
    if not bad.any():
        raise ArithmeticError("Non-reproducible decomposition")
    for i, t in enumerate(ttms):
        values[i, bad] = expm(t*a[bad])[:, degree//2-1, :].sum(axis=-1)
    if not np.isfinite(values).all():
        raise ArithmeticError("Non-finite direct exponential")
    stats.update(
        max_modulus=float(abs(values).max()), direct_nodes=int(bad.sum()),
        initial_residual=float(np.max(residual[~bad], initial=0.)),
    )
    return values, stats


def spectral(s, x, grid, full=False, log=None):
    """Reprice every strike without a premium floor or replacing failed nodes."""
    p = pilot.parameters(s, MODEL, x)
    phi, weights = gaussian_grid(grid.order, grid.cutoff)
    values, tests = linear_transform(p, s.chain.ttms, phi, grid.degree, grid.width)
    if log is not None:
        log.append(tests["direct_nodes"])
    if (tests["max_modulus"] > 1+1e-8 or tests["initial_residual"] > 1e-9
            or tests["peak_real_eigenvalue"] > 1e-8 or tests["max_sum_abs_weights"] > 1e5):
        raise ArithmeticError(f"Transform stability check failed {tests}")
    px = prices(s, p, phi, weights, values)
    for i, a in enumerate(px):
        k = s.chain.strikes_ttms[i]
        is_call = s.chain.optiontypes_ttms[i] == "C"
        premium = a/s.chain.discfactors[i]
        low = np.maximum(np.where(is_call, 1.-k, k-1.), 0.)
        if (not np.isfinite(a).all() or np.any(premium <= low)
                or np.any(premium >= np.where(is_call, 1., k))):
            raise ArithmeticError("Price outside Black bounds")
        if full:
            calls = premium + np.where(is_call, 0., 1.-k)
            ordered, ix = np.unique(k, return_inverse=True)
            vals = np.array([calls[ix == j].mean() for j in range(len(ordered))])
            slopes = np.diff(vals)/np.diff(ordered)
            if (np.max(abs(calls-vals[ix])) > 1e-10 or np.any(slopes > 1e-9)
                    or np.any(slopes < -1.-1e-9) or np.any(np.diff(slopes) < -1e-9)):
                raise ArithmeticError("Parity or call shape check failed")
    iv = pilot.invert(s.chain, px)
    if not np.isfinite(iv).all() or np.any(iv <= 0) or iv.shape != s.mid.shape:
        raise ArithmeticError("Failed Black inversion")
    if not full:
        return iv
    return dict(pilot.score(s, iv), prices=px, tests=tests, grid=asdict(grid))


def optimize(s, start_id, start, grid, budget):
    """One continuous fixed-resolution objective, with the PDE solver tolerances."""
    scale = 100*np.sqrt(s.weights)
    invalid, calls = 0, 0
    last = None
    nodes = []

    def residual(x):
        nonlocal invalid, calls, last
        calls += 1
        try:
            return scale*(spectral(s, x, grid, log=nodes)-s.mid)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            invalid += 1
            last = str(exc)
            return np.full(len(scale), 1000.)

    initial = np.linalg.norm(scale*(spectral(s, start, grid)-s.mid))
    t0 = perf_counter()
    opt = least_squares(residual, start, bounds=BOUNDS, max_nfev=budget, **SOLVER)
    elapsed = perf_counter()-t0
    if np.all(opt.fun == 1000.):
        raise ArithmeticError(f"{s.case.label} {start_id} unusable final vector")
    err = float(np.linalg.norm(opt.fun))
    print(s.case.label, start_id, grid.degree, "score", err, "x", opt.x, "nfev",
          opt.nfev, "invalid", invalid, "seconds", elapsed, flush=True)
    return dict(
        id=start_id, start=start, start_rmse_pp=initial, x=opt.x, grid=asdict(grid),
        parameters=pilot.october.pdict(pilot.parameters(s, MODEL, opt.x)),
        active_bounds=pde.active_bounds(opt.x), max_nfev=budget, status=int(opt.status),
        success=bool(opt.success), valid=True, message=opt.message, optimality=opt.optimality,
        nfev=opt.nfev, njev=opt.njev, calls=calls, invalid_calls=invalid, last_error=last,
        rmse_pp=err, seconds=elapsed, direct_nodes=sum(nodes),
    )


def check(s, rec):
    """Validate the independent winner at fixed coordinates using two distinct solvers."""
    x = np.asarray(rec["refinement"]["x"])
    t = perf_counter()
    levels = {}
    for key, grid in (("refined", REFINE), ("final", FINAL), ("wider", WIDE),
                      ("fourier", FOURIER)):
        levels[key] = spectral(s, x, grid, full=True)
    elapsed = perf_counter()-t
    np.testing.assert_allclose(
        levels["refined"]["rmse_pp"], rec["refinement"]["rmse_pp"], rtol=0, atol=1e-9,
    )
    rec.update(levels)
    rec.update(spectral_checks_seconds=elapsed, status="PDE repricing")
    save(output(s.case.label, "chebyshev"), rec)
    ref = pde.evaluate(s, x, pilot.GRID)
    values = pilot.flat(levels["final"]["ivols"])
    gaps = {
        k: float(100*np.max(abs(values-pilot.flat(r["ivols"]))))
        for k, r in dict(levels, pde=ref).items() if k != "final"
    }
    rec.update(
        pde=ref, max_gap_pp=gaps, validation_seconds=elapsed+ref["seconds"],
        status="completed" if rec["refinement"]["success"] and all(
            r["success"] for r in rec["runs"]
        ) and max(gaps.values()) <= .005 else "review",
    )
    save(output(s.case.label, "chebyshev"), rec)
    print(s.case.label, rec["status"], rec["final"]["rmse_pp"], gaps, flush=True)


def calibrate(label, validation_only=False):
    """Serial starts within a surface, with no reference fit used for initialisation."""
    s, _ = load(label)
    path = output(label, "chebyshev")
    if validation_only:
        rec = pilot.read(path)
        assert rec["input_hashes"] == s.hashes and rec["physical"] == s.hist
        check(s, rec)
        return
    rec = metadata(s, "chebyshev")
    preliminary, runs = [], []
    for key, x0 in pilot.start_vectors(s, MODEL).items():
        warm = optimize(s, key, x0, INITIAL, 4)
        preliminary.append(warm)
        rec.update(initial=preliminary, runs=runs, status="search")
        save(path, rec)
        result = optimize(s, key, warm["x"], SEARCH, 96)
        runs.append(result)
        save(path, rec)
    best, selected = select(s, "chebyshev", runs)
    rec.update(selected)
    rec.update(status="refining")
    save(path, rec)
    r = optimize(s, "refine", best["x"], REFINE, 70)
    steps = preliminary + runs + [r]
    rec.update(
        refinement=r, parameters=r["parameters"], active_bounds=r["active_bounds"],
        optimizer_seconds=sum(o["seconds"] for o in steps),
        calls=sum(o["calls"] for o in steps), status="checking",
    )
    save(path, rec)
    check(s, rec)


class Locals(Enum):
    CALIBRATION = 1


def run_local(local: Locals = Locals.CALIBRATION):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", choices=LABELS)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    labels = [args.snapshot] if args.snapshot else list(LABELS)
    if local is Locals.CALIBRATION:
        with ProcessPoolExecutor(max_workers=len(labels)) as pool:
            jobs = [pool.submit(calibrate, key, args.validation_only) for key in labels]
            for job in jobs:
                job.result()


if __name__ == '__main__':
    run_local(local=Locals.CALIBRATION)

