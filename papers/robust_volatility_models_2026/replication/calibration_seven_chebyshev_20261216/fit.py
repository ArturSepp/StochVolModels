"""Seven matched time-homogeneous Chebyshev calibrations on four frozen OCA chains.

Run as a package from the SVM checkout. All model evaluations in the optimisation
use the package Chebyshev transform and fixed-panel Lewis inversion. The final
comparison uses the adaptive package vanilla pricer and retains every quote.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from enum import Enum, auto
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time
import traceback

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, roots_legendre

from stochvolmodels.models.one_factor import (
    ExpOUParams, GarchDiffusionParams, GaussianVolParams, HestonParams, LogSvParams,
    ThreeHalvesParams, factor_width,
)
from stochvolmodels.pricers.chebyshev_pricer import (
    ChebyshevGrid, ChebyshevPricer, chebyshev_transform,
)
from ..calibration_chebyshev_fixed_kappa_20261216.benchmarks import (
    LABELS, load, pilot, save,
)

HERE = Path(__file__).resolve().parent
MODELS = ("Heston", "Gaussian", "ExpOU", "Linear", "Quadratic", "GARCH", "ThreeHalves")
SOLVER = dict(diff_step=5e-4, x_scale="jac", ftol=2e-7, xtol=2e-7, gtol=2e-6)
ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError)


def path(label, name):
    return HERE / f"{pilot.CASES[label].stem}_{name.lower()}.json"


def design(s, name):
    """Optimise variance targets as square roots except for native Heston coordinates."""
    v, m = s.chain.get_chain_atm_vols()[[0, -1]]
    h = s.hist
    if name == "Heston":
        return ("v0", "theta", "rho", "volvol"), pilot.BOUNDS[name], pilot.start_vectors(s, name)
    if name in ("Linear", "Quadratic"):
        lo, hi = [.025, .01, -3., .2], [.8, 1., 0. if name == "Linear" else 3., 5.]
        fields = ("sigma0", "theta", "beta", "volvol")
        a, b = pilot.start_vectors(s, "LogSV").values()
        if name == "Linear":
            a[2] = min(a[2], -.25)
            b[2] = min(b[2], -.75)
            b[3] = 3.
    else:
        fields = ("initial_vol", "target_vol", "rho", "volvol")
        rho = -.55 if s.case.label == "SPXW" else -.2
        upper = 0. if name in ("ExpOU", "GARCH") else .8
        if name == "Gaussian":
            low, high, u, w = .01, 5., 2.0*v, 4.5*v
        elif name == "ExpOU":
            low, high, u, w = .2, 5., 1.5, 3.5
        elif name == "GARCH":
            low, high, u, w = .4, 12., 3., 7.
        elif name == "ThreeHalves":
            low, high, u, w = .4, 12./h["theta"], 3./v, 7./v
        else:
            raise KeyError(name)
        lo, hi = [.025, .01, -.98, low], [.8, 1., upper, high]
        a = [v, m, rho, u]
        b = [v, 1.4*m, .25 if upper > 0 and s.case.label == "TLT+" else -.12, w]
    bounds = np.array([lo, hi])
    return fields, bounds, dict(A=np.clip(a, *bounds), B=np.clip(b, *bounds))


def params(s, name, x):
    v, m, r, u = x
    h = s.hist
    k = h["kappa"]
    if name == "Heston":
        return HestonParams(v, m, k, r, u)
    if name == "Gaussian":
        return GaussianVolParams(v, m, k, u, r)
    if name == "ExpOU":
        return ExpOUParams(v, np.log(m), k, u, r)
    if name == "Linear":
        return LogSvParams(v, m, k, 0., r, u)
    if name == "Quadratic":
        return LogSvParams(v, m, h["kappa1"], h["kappa2"], r, u)
    if name == "GARCH":
        return GarchDiffusionParams(v*v, m*m, k, u, r)
    if name == "ThreeHalves":
        return ThreeHalvesParams(v*v, k, k/(m*m), u, r)
    raise KeyError(name)


def grid_for(p, name, n, wide=1.):
    """Control oscillations and truncate in the corresponding physical state units."""
    width = factor_width(p)
    if name == "ExpOU":
        width = min(width, 6.0)
    elif name in ("Quadratic", "Linear"):
        width = min(4.5, max(2.6, 1.65*np.hypot(p.beta, p.volvol)))
    elif name == "GARCH":
        width = min(8., max(4., p.volvol*1.15))
    elif name == "ThreeHalves":
        width = 6.
    if n < 70 and name in ("Linear", "Quadratic", "GARCH", "ExpOU"):
        width *= .9
    return ChebyshevGrid(n, width * wide)


@lru_cache(maxsize=8)
def nodes(order):
    """Dyadic outer intervals keep the wing phases resolved."""
    z, w = roots_legendre(order)
    edges = np.array([0., 1., 4., 16., 64., 256., 512., 1024., 2048.])
    if order < 40:
        edges = edges[:-1]
    half = np.diff(edges)[:, None]/2
    u = (edges[:-1, None] + half*(1+z)).ravel()
    return -.5+1j*u, (half*w).ravel()/(np.pi*(u*u+.25))


def invert(chain, px):
    """Require strictly positive time values. Inversion is in normalised forward units."""
    for k, kind, d, a in zip(chain.strikes_ttms, chain.optiontypes_ttms,
                             chain.discfactors, px, strict=True):
        call = kind == "C"
        if (not np.isfinite(a).all() or np.any(a <= d*np.maximum(np.where(call, 1-k, k-1), 0))
                or np.any(a >= d*np.where(call, 1., k))):
            raise ArithmeticError("premium outside open Black bounds")
    iv = pilot.invert(chain, px)
    if not np.isfinite(iv).all() or np.any(iv <= 0):
        raise ArithmeticError("IV inversion failed")
    return iv


class Objective:
    """One fixed Fourier grid per least-squares stage and a Black control variate."""

    def __init__(self, s, name, n, order, width=None):
        self.width = width
        self.s, self.name, self.n = s, name, n
        c = s.chain
        self.phi, weights = nodes(order)
        self.rows, self.black = [], []
        for i, (k, kind) in enumerate(zip(c.strikes_ttms, c.optiontypes_ttms, strict=True)):
            sd = .16*np.sqrt(c.ttms[i])
            d1 = -np.log(k)/sd+.5*sd
            call = ndtr(d1) - k*ndtr(d1-sd)
            self.black.append(np.where(kind == "C", call, call + k - 1))
            self.rows.append(k[:, None]*np.exp(np.log(k)[:, None]*self.phi)*weights)
        self.control = np.exp(.5*.16**2*c.ttms[:, None]*self.phi*(1+self.phi))
        self.scale = 100*np.sqrt(s.weights)
        self.calls = self.rejected = 0
        self.last_error = None

    def evaluate(self, x):
        p = params(self.s, self.name, x)
        c = self.s.chain
        grid = ChebyshevGrid(self.n, self.width) if self.width else grid_for(p, self.name, self.n)
        f = chebyshev_transform(p, c.ttms, self.phi, grid=grid)
        px = [d*(b-(a@g).real) for d, b, a, g in zip(
            c.discfactors, self.black, self.rows, f-self.control, strict=True)]
        return invert(c, px)

    def __call__(self, x):
        self.calls += 1
        try:
            return self.scale*(self.evaluate(x) - self.s.mid)
        except ERRORS as exc:
            self.rejected += 1
            self.last_error = str(exc)
            return np.full_like(self.scale, 1000.)


def stage(s, name, key, x, n, order, budget, width=None, bounds=None):
    if bounds is None:
        _, bounds, _ = design(s, name)
    t, cpu = perf_counter(), process_time()
    obj = Objective(s, name, n, order, width)
    res = least_squares(obj, x, bounds=bounds, max_nfev=budget, **SOLVER)
    valid = bool(np.isfinite(res.fun).all() and np.linalg.norm(res.fun) < 100)
    rec = dict(stage=key, degree=n, width=width, order=order, x0=x, x=res.x, nfev=res.nfev,
               calls=obj.calls, rejected=obj.rejected, error=obj.last_error, valid=valid,
               rmse_pp=float(np.linalg.norm(res.fun)), success=bool(res.success and valid),
               message=res.message, optimality=res.optimality, cpu_s=process_time()-cpu,
               wall_s=perf_counter()-t)
    print(s.case.label, name, key, n, round(rec["rmse_pp"], 7), res.x.round(5),
          obj.calls, obj.rejected, round(rec["wall_s"], 1), flush=True)
    return rec


def calibrate(label, name, resume):
    """Two deterministic starts followed by full-vector refinement on the same fine grid."""
    s, _ = load(label)
    fields, bounds, starts = design(s, name)
    out = path(label, name)
    if resume and out.exists():
        old = pilot.read(out)
        assert old["physical"] == s.hist and old["input_hashes"] == s.hashes
        if old["status"] in ("fitted", "validated"):
            return
    assert np.all(s.chain.forwards == 1.) and len(s.groups) == 4
    # Warm the IV kernel before timing. No archived parameter or price enters the objective.
    pilot.invert(s.chain, [np.full(len(g), .05) for g in s.groups])
    rec = dict(market=label, model=name, date=s.case.date, physical=s.hist, input_hashes=s.hashes,
               fields=fields, bounds=bounds, solver=SOLVER, runs=[], status="search")
    candidates = []
    for key, x in starts.items():
        degree = 56
        run = stage(s, name, key, x, degree, 28, 55)
        rec["runs"].append(run)
        if not run["valid"]:
            run = stage(s, name, key+"-retry", x, 76, 44, 55)
            rec["runs"].append(run)
        if run["valid"]:
            candidates.append(run)
        save(out, rec)
    if not candidates:
        raise ArithmeticError(f"failed starts {label} {name}")
    best = min(candidates, key=lambda r: r["rmse_pp"])
    fine = stage(s, name, "refine", best["x"], 80, 44, 40)
    rec["runs"].append(fine)
    if not fine["valid"]:
        raise ArithmeticError(f"failed refinement {label} {name}")
    finish(s, name, rec, fine)
    save(out, rec)


def finish(s, name, rec, fine):
    x = np.array(fine["x"])
    fields, (lo, hi), _ = design(s, name)
    par = params(s, name, x)
    active = [key+side for key, a, b in zip(fields, (x-lo)/(hi-lo), (hi-x)/(hi-lo))
              for side, dist in ((" min", a), (" max", b)) if dist < 1e-4]
    rec.update(parameters={k: v for k, v in asdict(par).items() if v is not None},
               x=x, active=active, status="fitted", success=fine["success"],
               optimizer_s=sum(r["wall_s"] for r in rec["runs"]),
               cpu_s=sum(r["cpu_s"] for r in rec["runs"]),
               calls=sum(r["calls"] for r in rec["runs"]))


def validate(label, name, resume):
    """Adaptive Fourier inversion and an independent increase in state resolution."""
    s, _ = load(label)
    out = path(label, name)
    rec = pilot.read(out)
    assert rec["physical"] == s.hist and rec["input_hashes"] == s.hashes
    if resume and rec["status"] == "validated":
        return
    assert rec["status"] in ("fitted", "review", "validated")
    t0 = perf_counter()
    p = params(s, name, rec["x"])
    grids = rec.get("grids", [(96, 1.), (128, 1.15)])
    tests = []
    for n, wide in grids:
        grid = (ChebyshevGrid(n, wide) if "grids" in rec else grid_for(p, name, n, wide))
        t = perf_counter()
        px = ChebyshevPricer(grid, spatial_tol=None).price_chain(s.chain, p)
        elapsed = perf_counter()-t
        iv = invert(s.chain, px)
        check_shape(s, px)
        tests.append(dict(pilot.score(s, iv), grid=asdict(grid), prices=list(px), seconds=elapsed))
    a, b = (pilot.flat(v["ivols"]) for v in tests)
    diff = float(np.max(abs(a-b))*100)
    last = rec["runs"][-1]
    search_iv = Objective(s, name, last["degree"], last["order"],
                          last.get("width")).evaluate(rec["x"])
    assert abs(pilot.score(s, search_iv)["rmse_pp"]-last["rmse_pp"]) < 1e-7
    opt_gap = float(np.max(abs(search_iv-b))*100)
    ok = rec["success"] and max(diff, opt_gap) <= .005
    rec.update(check=tests[0], final=tests[1], max_grid_pp=diff, max_optimizer_pp=opt_gap,
               validation_s=perf_counter()-t0, status="validated" if ok else "review")
    save(out, rec)
    print(label, name, rec["status"], tests[-1]["rmse_pp"], diff, opt_gap, flush=True)


def check_shape(s, px):
    c = s.chain
    for k, kind, d, a in zip(c.strikes_ttms, c.optiontypes_ttms, c.discfactors, px, strict=True):
        call = a/d + np.where(kind == "C", 0., 1-k)
        strikes, ix = np.unique(k, return_inverse=True)
        y = np.array([call[ix == j].mean() for j in range(len(strikes))])
        slopes = np.diff(y)/np.diff(strikes)
        if (np.max(abs(y[ix]-call)) > 1e-9 or slopes.max() > 1e-8
                or slopes.min() < -1-1e-8 or np.diff(slopes).min() < -1e-8):
            raise ArithmeticError("call parity, monotonicity or convexity failed")


class Locals(Enum):
    FIT = auto()
    CHECK = auto()


def run_local(local=Locals.FIT, workers=8, model=None, label=None, resume=True):
    """Isolate each model/surface and report failed jobs after processing the queue."""
    jobs = [(m, v) for v in MODELS for m in LABELS
            if (not model or v == model) and (not label or m == label)]
    failed = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(calibrate if local == Locals.FIT else validate,
                               *job, resume): job for job in jobs}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception:
                traceback.print_exc()
                failed.append(futures[future])
    if failed:
        raise RuntimeError(f"failed {failed}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--label", choices=LABELS)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    run_local(Locals.CHECK if args.check else Locals.FIT, args.workers, args.model, args.label,
              not args.redo)
