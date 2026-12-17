"""Chebyshev surface fits with a finite stationary second moment of variance.

Retain the original study's quotes, historical speeds, parameter boxes and
martingale conditions. Enforce the stationary moment inside every optimisation
step. Never write to the baseline study directory.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from enum import Enum, auto
from pathlib import Path
from time import perf_counter, process_time
import traceback

import numpy as np
from scipy.optimize import least_squares
from scipy.special import kve

from .wing import WingObjective, damped_calls
from ..calibration_seven_chebyshev_20261216 import fit as base
from ..calibration_seven_chebyshev_20261216 import verify as ref

HERE = Path(__file__).resolve().parent
ACTIVE = ("GARCH", "Linear")
MAIN = 1e-4
SENS = .01
TOL = .005


def output(label, name, margin=MAIN):
    prefix = "buffer_" if margin == SENS else ""
    return HERE / (prefix + base.path(label, name).name)


def usage(p, name):
    """Fraction of the critical squared-noise level, when the restriction is active."""
    if name == "GARCH":
        return p.volvol**2/(2*p.kappa)
    if name == "Linear":
        return 3*(p.beta**2+p.volvol**2)/(2*p.kappa1)
    return None


def moments(p, name):
    """Stationary E[V] and E[V²] in annualised decimal units under the pricing law."""
    if name in ACTIVE:
        z = usage(p, name)
        if z >= 1:
            raise ValueError("infinite stationary second moment of variance")
        if name == "GARCH":
            return p.theta, p.theta**2/(1-z)
        return p.theta**2/(1-z/3), p.theta**4/((1-z/3)*(1-2*z/3)*(1-z))
    if name == "Quadratic":
        # GIG density proportional to x^(h-1) exp(-A/x - C*x).
        v = p.beta**2+p.volvol**2
        h = 2*(p.kappa2*p.theta-p.kappa1)/v-1
        a, c = 2*p.kappa1*p.theta/v, 2*p.kappa2/v
        if min(a, c) <= 0:
            raise ValueError("expected strictly positive GIG coefficients")
        arg = 2*np.sqrt(a*c)
        return tuple((a/c)**j*kve(h+2*j, arg)/kve(h, arg) for j in (1, 2))
    if name == "ThreeHalves":
        if min(p.a, p.c) <= 0:
            raise ValueError("require a positive 3/2 drift and inverse-gamma shape above two")
        mean = p.a/(p.c+.5*p.volvol**2)
        return mean, mean*p.a/p.c
    if p.kappa <= 0:
        raise ValueError("require a positive mean-reversion speed")
    v = p.volvol**2/(2*p.kappa)
    if name == "Gaussian":
        return p.theta**2+v, p.theta**4+6*p.theta**2*v+3*v**2
    if name == "ExpOU":
        return np.exp(2*p.m+2*v), np.exp(4*p.m+8*v)
    if name == "Heston":
        return p.theta, p.theta*(p.theta+v)
    raise ValueError(name)


def domain(s, name, margin):
    """Rectangular coordinates mapping into the admissible native parameter set."""
    _, (lo, hi), _ = base.design(s, name)
    lo, hi = lo.copy(), hi.copy()
    k = s.hist["kappa"]
    if name == "GARCH":
        hi[3] = min(hi[3], np.sqrt(2*k*(1-margin)))
        # Shift rho away from zero for relative finite differences at its upper bound.
        lo[2] -= 1
        hi[2] -= 1
    elif name == "Linear":
        # y[3] = total diffusion, y[2]-1 = fraction of allowed negative leverage.
        hi[3] = np.sqrt(2*k*(1-margin)/3)
        if hi[3] > min(3., 5.) or hi[3] <= .2:
            raise ValueError("historical speed outside the study's coordinate range")
        lo[2], hi[2] = 1., 2.
    elif name == "ExpOU":
        lo[2] -= 1
        hi[2] -= 1
    return lo, hi


def decode(name, y):
    x = np.array(y, dtype=float)
    if name in ("ExpOU", "GARCH"):
        x[2] += 1
    elif name == "Linear":
        room = np.sqrt(max(0., y[3]**2-.2**2))
        x[2] = -(y[2]-1)*room
        x[3] = np.sqrt(.2**2 + (1-(y[2]-1)**2)*room**2)
    return x


def encode(name, x):
    y = np.array(x, dtype=float)
    if name in ("ExpOU", "GARCH"):
        y[2] -= 1
    elif name == "Linear":
        y[3] = np.hypot(x[2], x[3])
        y[2] = 1-x[2]/np.sqrt(max(1e-16, y[3]**2-.2**2))
    return y


def solve(s, name, margin, key, start, n, order, width, budget):
    lo, hi = domain(s, name, margin)
    initial = np.clip(start, lo, hi)
    start_wall, cpu = perf_counter(), process_time()
    cls = WingObjective if name == "GARCH" and key == "spxw-polish" else base.Objective
    objective = cls(s, name, n, order, width)

    def residual(y):
        x = decode(name, y)
        p = base.params(s, name, x)
        if name in ACTIVE:
            assert usage(p, name) <= 1-margin+1e-12
        else:
            assert np.isfinite(moments(p, name)).all()
        return objective(x)

    opt = least_squares(residual, initial, bounds=(lo, hi), max_nfev=budget, **base.SOLVER)
    score = float(np.linalg.norm(opt.fun))
    x = decode(name, opt.x)
    valid = np.isfinite(score) and score < 100
    result = dict(stage=key, x0=decode(name, initial), x=x, y=opt.x, degree=n,
                  order=order, width=width, rmse_pp=score if valid else None,
                  calls=objective.calls, rejected=objective.rejected, nfev=opt.nfev,
                  success=bool(opt.success and valid), message=opt.message,
                  error=objective.last_error, optimality=opt.optimality,
                  cpu_s=process_time()-cpu, wall_s=perf_counter()-start_wall)
    print(s.case.label, name, margin, key, round(score, 6), x.round(6),
          objective.calls, objective.rejected, round(result["wall_s"], 1), flush=True)
    return result


def fit(label, name, margin=MAIN, resume=True):
    s, _ = base.load(label)
    oldfile = base.path(label, name)
    old = base.pilot.read(oldfile)
    dest = output(label, name, margin)
    assert old["input_hashes"] == s.hashes and old["physical"] == s.hist
    assert old["status"] == "validated" and old["success"]
    digest = base.pilot.digest(oldfile)
    if resume and dest.exists():
        done = base.pilot.read(dest)
        assert done["baseline_sha256"] == digest and done["margin"] == margin
        if done["status"] in ("fitted", "validated"):
            return
    base.pilot.invert(s.chain, [np.array(a) for a in old["final"]["prices"]])
    fields, bounds, _ = base.design(s, name)
    previous = base.params(s, name, old["x"])
    runs = []
    meta = dict(market=label, date=s.case.date, model=name, margin=margin,
                input_hashes=s.hashes, physical=s.hist, baseline_sha256=digest,
                baseline_rmse_pp=old["final"]["rmse_pp"], baseline_x=old["x"],
                baseline_usage=usage(previous, name), fields=fields, bounds=bounds,
                search_bounds=domain(s, name, margin), solver=base.SOLVER,
                status="search", runs=runs)
    if name in ACTIVE:
        cap = domain(s, name, margin)[1][3]
        width = 6. if name == "GARCH" else 4.
        if margin == MAIN:
            v, m = s.chain.get_chain_atm_vols()[[0, -1]]
            lev = .60 if label == "SPXW" else .20
            a = [v, m, -1-lev if name == "GARCH" else 1+lev, .98*cap]
            b = [1.18*v, 1.25*m, -1.12 if name == "GARCH" else 1.35, .78*cap]
            for key, start in (("A", a), ("B", b)):
                run = solve(s, name, margin, key, start, 56, 28, width*.73, 55)
                runs.append(run)
                if not run["success"]:
                    runs.append(solve(s, name, margin, key+"-retry", start, 76, 44,
                                      width*.86, 68))
                base.save(dest, meta)
            best = min((run for run in runs if run["success"]), key=lambda r: r["rmse_pp"])
            initial = best["y"]
        else:
            initial = encode(name, base.pilot.read(output(label, name))["x"])
        fine = solve(s, name, margin, "refine", initial, 84, 44, width, 50)
        grids = [(100, width*1.05), (128, width*1.23)]
    else:
        assert margin == MAIN
        last = old["runs"][-1]
        fine = solve(s, name, margin, "restart", encode(name, old["x"]),
                     last["degree"], last["order"], last.get("width"), 35)
        grids = [(old[k]["grid"]["degree"], old[k]["grid"]["width"])
                 for k in ("check", "final")]
    runs.append(fine)
    finish(s, name, margin, meta, fine, grids)


def finish(s, name, margin, meta, fine, grids):
    dest = output(s.case.label, name, margin)
    fields, bounds, _ = base.design(s, name)
    runs = meta["runs"]
    assert fine["success"], fine
    x = np.asarray(fine["x"])
    p = base.params(s, name, x)
    assert np.all(x >= bounds[0]-1e-12) and np.all(x <= bounds[1]+1e-12)
    mean, second = moments(p, name)
    assert np.isfinite([mean, second]).all() and second >= mean**2 > 0
    ratio = usage(p, name)
    hits = [k+side for k, a, b in zip(fields, (x-bounds[0])/(bounds[1]-bounds[0]),
                                     (bounds[1]-x)/(bounds[1]-bounds[0]))
            for side, dist in ((" min", a), (" max", b)) if dist < 1e-4]
    if ratio is not None and 1-margin-ratio < 1e-6:
        hits.append("moment")
    meta.update(status="fitted", grids=grids, x=x, active=hits, usage=ratio,
                parameters={k: v for k, v in asdict(p).items() if v is not None},
                mean_variance=mean, second_moment=second, moment_ratio=second/mean**2,
                optimizer_s=sum(r["wall_s"] for r in runs), calls=sum(r["calls"] for r in runs),
                cpu_s=sum(r["cpu_s"] for r in runs))
    base.save(dest, meta)


def batch(label, name, resume):
    fit(label, name, MAIN, resume)
    if name in ACTIVE:
        fit(label, name, SENS, resume)


def validate(label, name, margin, resume):
    s, _ = base.load(label)
    dest = output(label, name, margin)
    r = base.pilot.read(dest)
    assert r["baseline_sha256"] == base.pilot.digest(base.path(label, name))
    assert r["input_hashes"] == s.hashes and r["physical"] == s.hist
    if r["status"] == "validated" and resume:
        return
    assert r["status"] in ("fitted", "review", "validated")
    wing = label == "SPXW" and name == "GARCH"
    if (label == "SPXW" and name in ACTIVE
            and r["runs"][-1]["stage"] not in ("spxw-polish", "resolve-wing")):
        base.pilot.invert(s.chain, [np.full(len(g), .05) for g in s.groups])
        initial = encode(name, r["x"])
        degree, width = (80, 5.) if wing else (100, 4.8)
        fit2 = solve(s, name, margin, "spxw-polish", initial, degree, 44, width, 45)
        r["runs"].append(fit2)
        grids = [(100, 6.3), (128, 7.38)] if wing else [(110, 4.9), (132, 5.4)]
        finish(s, name, margin, r, fit2, grids)
    if label == "SPXW" and name == "Linear" and r["runs"][-1]["stage"] != "resolve-wing":
        base.pilot.invert(s.chain, [np.full(len(g), .05) for g in s.groups])
        # Concentrate more nodes on the short call while retaining wider independent grids.
        finer = solve(s, name, margin, "resolve-wing", encode(name, r["x"]), 96, 44, 4., 40)
        r["runs"].append(finer)
        finish(s, name, margin, r, finer, [(120, 5.1), (132, 5.4)])
    p = base.params(s, name, r["x"])
    t0 = perf_counter()
    tests = []
    for n, w in r["grids"]:
        grid = base.ChebyshevGrid(n, w)
        px = base.ChebyshevPricer(grid, spatial_tol=None).price_chain(s.chain, p)
        if wing:
            damped_calls(s.chain, p, px, "final" if tests else "check")
        base.check_shape(s, px)
        iv = base.invert(s.chain, px)
        tests.append(dict(base.pilot.score(s, iv), grid=asdict(grid), prices=list(px)))
    fine = r["runs"][-1]
    cls = WingObjective if wing else base.Objective
    search = cls(s, name, fine["degree"], fine["order"], fine["width"])
    opt_iv = search.evaluate(r["x"])
    np.testing.assert_allclose(base.pilot.score(s, opt_iv)["rmse_pp"], fine["rmse_pp"],
                               rtol=0, atol=1e-8)
    gap1 = 100*np.max(abs(iv-base.pilot.flat(tests[0]["ivols"])))
    gap2 = 100*np.max(abs(iv-opt_iv))
    check_time = perf_counter()-t0
    t = perf_counter()
    if name in ("Heston", "Gaussian", "ThreeHalves"):
        independent = ref.price(s, p, name)
        method = "Analytical"
    else:
        a = ref.price(s, p, name, (900, 144))
        b = ref.price(s, p, name, (1800, 288))
        independent = [(4*y-x)/3 for x, y in zip(a, b, strict=True)]
        method = "PDE"
    if wing:
        damped_calls(s.chain, p, independent, "pde")
    base.check_shape(s, independent)
    reference = base.invert(s.chain, independent)
    gap3 = 100*np.max(abs(iv-reference))
    r.update(status="validated" if max(gap1, gap2, gap3) < TOL else "review",
             max_grid_pp=gap1, max_optimizer_pp=gap2, max_independent_pp=gap3,
             check=tests[0], final=tests[1], check_s=check_time, ref_s=perf_counter()-t,
             reference_method=method, reference=base.pilot.score(s, reference))
    base.save(dest, r)
    print(label, name, margin, r["status"], r["final"]["rmse_pp"], gap1, gap2, gap3,
          flush=True)
    if r["status"] != "validated":
        raise ArithmeticError(f"unresolved prices {label} {name}")


class Locals(Enum):
    FIT = auto()
    VALIDATE = auto()


def run_local(local=Locals.FIT, workers=8, resume=True, only=None):
    order = (*ACTIVE, "Quadratic", "ExpOU", "ThreeHalves", "Gaussian", "Heston")
    jobs = [(k, n) for n in order for k in base.LABELS if only is None or only == n]
    failed = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if local == Locals.FIT:
            futures = {pool.submit(batch, *job, resume): job for job in jobs}
        else:
            futures = {pool.submit(validate, *job, margin, resume): (*job, margin)
                       for job in jobs for margin in ((MAIN, SENS) if job[1] in ACTIVE
                                                      else (MAIN,))}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception:
                traceback.print_exc()
                failed.append(futures[future])
    if failed:
        raise RuntimeError(f"Failed cases {failed}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--model", choices=base.MODELS)
    cli.add_argument("--redo", action="store_true")
    args = cli.parse_args()
    run_local(Locals.VALIDATE if args.check else Locals.FIT, args.workers,
              not args.redo, args.model)
