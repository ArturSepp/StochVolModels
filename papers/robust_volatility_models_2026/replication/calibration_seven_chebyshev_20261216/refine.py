"""Check wide domains and isolate the effect of the GARCH volatility cap."""

from concurrent.futures import ProcessPoolExecutor
from enum import Enum, auto
from time import perf_counter, process_time

import numpy as np

from scipy.optimize import least_squares

from .fit import (HERE, LABELS, SOLVER, ChebyshevGrid, ChebyshevPricer, Objective,
                  check_shape, design, finish,
                  invert, load, params, path, pilot, save, stage, validate)


def polish(label, name):
    out = path(label, name)
    r = pilot.read(out)
    if "grids" in r:
        if r["status"] != "validated":
            validate(label, name, False)
        return
    s, _ = load(label)
    orig = dict(r)
    orig["runs"] = list(r["runs"])
    assert r["status"] in ("review", "validated")
    if name == "GARCH":
        n, w = 92, 12.
        grids = [(104, 12.5), (128, 14.)]
    elif name == "ThreeHalves":
        n, w = 92, 8.35
        grids = [(104, 8.65), (120, 9.4)]
    else:
        raise ValueError(name)
    pilot.invert(s.chain, [np.array(px) for px in r["final"]["prices"]])
    fine = stage(s, name, "wide", np.array(r["x"]), n, 44, 30, width=w)
    if not fine["valid"]:
        raise ArithmeticError(f"{label} {name} wide solve failed")
    r["runs"].append(fine)
    if name == "GARCH" and label == "TLT+":
        # Recheck both basins on the enlarged domain.
        other = stage(s, name, "wide-alt", np.array(orig["runs"][0]["x"]), n, 44, 30, width=w)
        r["runs"].append(other)
        if other["rmse_pp"] < fine["rmse_pp"]:
            fine = other
    r["grids"] = grids
    r["initial_check"] = {k: orig[k] for k in ("max_grid_pp", "max_optimizer_pp",
                                             "optimizer_s", "validation_s", "status")}
    finish(s, name, r, fine)
    save(out, r)
    validate(label, name, False)


def sensitivity(cap):
    out = HERE / f"cap_{cap}.json"
    if out.exists():
        return
    s, _ = load("SPXW")
    name = "GARCH"
    rec = pilot.read(path("SPXW", name))
    _, bounds, _ = design(s, name)
    bounds[1, -1] = cap
    x = np.clip(rec["x"], *bounds)
    pilot.invert(s.chain, [np.array(px) for px in rec["final"]["prices"]])
    fit = stage(s, name, "cap", x, 92, 44, 38, width=12., bounds=bounds)
    p = params(s, name, fit["x"])
    checks = []
    start = perf_counter()
    for n, w in [(104, 12.5), (128, 14.)]:
        px = ChebyshevPricer(ChebyshevGrid(n, w), spatial_tol=None).price_chain(s.chain, p)
        check_shape(s, px)
        checks.append(invert(s.chain, px))
    scores = pilot.score(s, checks[-1])
    gap = float(100*max(abs(checks[0]-checks[1])))
    save(out, dict(cap=cap, run=fit, rmse_pp=scores["rmse_pp"], ivols=scores["ivols"],
                   max_grid_pp=gap, check_s=perf_counter()-start))
    print("SPXW cap", cap, scores["rmse_pp"], gap, flush=True)


def leverage_edge(name):
    """Re-centre the leverage coordinate to resolve gradients right at zero."""
    label = "TLT+"
    out = path(label, name)
    rec = pilot.read(out)
    if rec["runs"][-1]["stage"] == "edge":
        if rec["status"] != "validated":
            validate(label, name, False)
        return
    assert rec["status"] == "validated" and abs(rec["x"][2]) < 1e-5
    s, _ = load(label)
    pilot.invert(s.chain, [np.array(a) for a in rec["final"]["prices"]])
    _, (lo, hi), _ = design(s, name)
    x = np.array(rec["x"])
    shift = np.array([0., 0., 1., 0.])
    n, w = (92, 12.) if name == "GARCH" else (80, None)
    obj = Objective(s, name, n, 44, w)
    t, cpu = perf_counter(), process_time()
    res = least_squares(lambda y: obj(y+shift), x-shift, bounds=(lo-shift, hi-shift),
                        max_nfev=42, **SOLVER)
    err = float(np.linalg.norm(res.fun))
    assert res.success and err < rec["final"]["rmse_pp"]+.0001
    run = dict(stage="edge", x0=x, x=res.x+shift, calls=obj.calls, nfev=res.nfev,
               rejected=obj.rejected, message=res.message, degree=n, width=w, order=44,
               success=bool(res.success), valid=True, error=obj.last_error, rmse_pp=err,
               optimality=res.optimality, cpu_s=process_time()-cpu, wall_s=perf_counter()-t)
    rec["runs"].append(run)
    rec["edge_check_s"] = rec["validation_s"]
    finish(s, name, rec, run)
    save(out, rec)
    print(label, name, "edge", err, run["x"], flush=True)
    validate(label, name, False)


class Locals(Enum):
    ALL = auto()
    EDGE = auto()


def run_local(local=Locals.ALL):
    if local == Locals.EDGE:
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(leverage_edge, ("GARCH", "Linear", "ExpOU")))
        return
    if local != Locals.ALL:
        raise ValueError(local)
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(polish, label, name) for name in ("GARCH", "ThreeHalves")
                for label in LABELS]
        jobs += [pool.submit(sensitivity, cap) for cap in (10, 16)]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    run_local()
    run_local(Locals.EDGE)
