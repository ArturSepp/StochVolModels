"""Two-start unrestricted quadratic LogSV on the 38 direct-c surfaces.

Run from the repository root with -B -m and one numerical thread per process.
The four-parameter benchmark is replayed separately and never used as a third start.
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from enum import Enum
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
import stochvolmodels as svm
from ..calibration_panel_20261217 import study
from ..calibration_panel_20261217 import design

core, fd = study.core, study.independent
check = core.require
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROD = HERE.parent / "direct_c" / "results"
FILE = PROD / "fits.json"
CACHE = HERE / "checkpoints"
MODEL = "Quadratic"
FIELDS = ("sigma0", "theta", "kappa1", "kappa2", "beta", "epsilon")
MARGIN = 1e-4
CAP = 30.0
NEAR = 29.9
TOL = 1e-6


class Locals(Enum):
    RUN = "run"
    VERIFY = "verify"


def load():
    check(Path(svm.__file__).resolve().is_relative_to(ROOT / "src"), "Check PYTHONPATH")
    source = core.read(FILE)
    check(
        source["solver"] == core.SOLVER and source["margin"] == MARGIN,
        "Unexpected solver or margin",
    )
    records = {k: v for k, v in source["fits"].items() if k.endswith("/Quadratic")}
    check(len(records) == 38 and sum(r["quotes"] for r in records.values()) == 2665, "Panel count")
    return source, records


def hashes():
    files = [
        FILE,
        study.HERE / "quotes.csv",
        study.HERE / "design.json",
        Path(__file__),
        Path(core.__file__),
        Path(study.__file__),
        Path(design.__file__),
        Path(fd.__file__),
    ]
    return {p.resolve().relative_to(ROOT).as_posix(): core.digest(p) for p in files}


def write(path, record):
    text = json.dumps(record, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    tmp = path.with_suffix(".part")
    tmp.write_text(text, encoding="utf8", newline="\n")
    tmp.replace(path)


def floor(beta):
    return max(float(beta), 0.0) + MARGIN


def decode(y):
    """Search the nonnegative excess as a fraction of its beta-dependent range."""
    x = np.asarray(y, dtype=float).copy()
    low = floor(x[4])
    x[3] = min(CAP, low + x[3] * (CAP - low))
    return x


def encode(x):
    y = np.asarray(x, dtype=float).copy()
    low = floor(y[4])
    y[3] = (y[3] - low) / (CAP - low)
    return y


def extend(r, short):
    h = r["physical"]
    return np.array([*short[:2], h["kappa1"], h["kappa2"], *short[2:]], float)


def bounds(r):
    lo, hi = r["bounds"]
    return np.array([[*lo[:2], 0.05, 0.0, *lo[2:]], [*hi[:2], CAP, 1.0, *hi[2:]]])


def limits(r, x):
    lower, upper = bounds(r)
    lower[3], upper[3] = floor(x[4]), CAP
    check(np.isfinite(x).all() and np.all(lower <= x) and np.all(x <= upper), "K3 parameter bound")
    active = []
    for k, u, a, b in zip(FIELDS, x, lower, upper, strict=True):
        for side, edge in (("lower", a), ("upper", b)):
            if abs(u - edge) <= 1e-7 * max(1.0, abs(edge)):
                active.append(k + "." + side)
    return active


def native(x):
    return core.LogSvParams(
        sigma0=x[0], theta=x[1], kappa1=x[2], kappa2=x[3], beta=x[4], volvol=x[5]
    )


def price(s, r, x, shape=False):
    p = native(x)
    width = r["width"] or core.width(p, MODEL, r["degree"])
    iv, px = study.price(s, p, [r["degree"], width], r["order"], shape=shape)
    return iv, px, width


def surface(r):
    s = core.surface(study.HERE, r["market"])
    z = s.selected
    check(
        len(z) == r["quotes"] and z.delta.abs().min() > 0.05 and (z.weight > 0).all(),
        "Quote screen",
    )
    np.testing.assert_allclose(z.groupby("ttm").weight.sum(), 0.25, atol=1e-14, rtol=0)
    return s


def replay(r):
    s = surface(r)
    x = extend(r, r["x"])
    limits(r, x)
    iv, _, width = price(s, r, x)
    gap = abs(study.score(s, iv)["rmse_pp"] - r["rmse_pp"])
    ivgap = 100 * float(np.max(abs(iv - r["iv"])))
    check(
        gap <= TOL and ivgap <= TOL and abs(width - r["width_used"]) < 1.0e-11,
        "K1 replay " + r["market"],
    )
    return dict(rmse_gap_pp=gap, max_iv_gap_pp=ivgap)


def fit(r, solver):
    t0 = perf_counter()
    s = surface(r)
    ybounds = bounds(r)
    mid = s.selected.mid_iv.values
    scale = 100 * np.sqrt(s.selected.weight.values)

    def residual(y):
        try:
            iv, _, _ = price(s, r, decode(y))
            return scale * (iv - mid)
        except study.ERRORS:
            return np.full_like(mid, 1000.0)

    attempt = r["attempts"][-1]
    check(
        (attempt["degree"], attempt["order"], attempt["width"])
        == (r["degree"], r["order"], r["width"]),
        "Start grid",
    )
    check(len(attempt["runs"]) == 2, "Starts")
    runs = []
    for start in attempt["runs"]:
        x0 = extend(r, start["initial"])
        limits(r, x0)
        y0 = encode(x0)
        np.testing.assert_allclose(x0, decode(y0), atol=1e-13, rtol=0)
        tic = perf_counter()
        opt = least_squares(residual, y0, bounds=ybounds, **solver)
        x = decode(opt.x)
        val = float(np.linalg.norm(opt.fun))
        active = limits(r, x)
        runs.append(
            dict(
                initial=x0,
                x=x,
                rmse_pp=val,
                active_limits=active,
                success=bool(opt.success),
                optimizer_status=int(opt.status),
                message=opt.message,
                nfev=int(opt.nfev),
                optimality=opt.optimality,
                seconds=perf_counter() - tic,
            )
        )
    winner = min(range(2), key=lambda j: runs[j]["rmse_pp"])
    best = runs[winner]
    x = best["x"]
    iv, prices, width = price(s, r, x)
    scores = study.score(s, iv)
    check(abs(scores["rmse_pp"] - best["rmse_pp"]) < 1.0e-9, "Endpoint replay")
    try:
        study.invert(s.chain, np.split(prices, np.cumsum([len(ix) for ix in s.indices])[:-1]), True)
        shape = True
    except ValueError:
        shape = False
    speed = x[2] + x[3] * x[1]
    hl = 365 * math.log(2) / speed
    out = dict(
        market=r["market"],
        date=r["date"],
        asset=r["asset"],
        model=MODEL,
        degree=r["degree"],
        order=r["order"],
        width=r["width"],
        width_used=width,
        four_parameter_bounds=r["bounds"],
        fixed_x=extend(r, r["x"]),
        fixed_rmse_pp=r["rmse_pp"],
        runs=runs,
        winner=winner + 1,
        converged=best["success"],
        shape=shape,
        active_limits=best["active_limits"],
        x=x,
        parameters=dict(zip(FIELDS, x, strict=True)),
        m_C=x[3] - floor(x[4]),
        speed=speed,
        half_life_days=hl,
        speed_bound=bool(x[2] >= NEAR),
        short_half_life=bool(hl < 15.0),
        improvement_pp=r["rmse_pp"] - scores["rmse_pp"],
        iv=iv,
        **scores,
        fit_seconds=perf_counter() - t0,
    )
    return out


def reference(r, out):
    tic = perf_counter()
    s = surface(r)
    p = native(out["x"])
    a, b = [fd.reference(s.chain, p, MODEL, mesh) for mesh in fd.MESHES]
    prices = [(4 * y - z) / 3 for z, y in zip(a, b, strict=True)]
    ref = study.invert(s.chain, prices, True)
    gap = 100 * np.abs(ref - out["iv"])
    j = int(np.argmax(gap))
    q = s.selected.iloc[j]
    return dict(
        reference_iv=ref,
        reference_gap_pp=gap[j],
        reference_rmse_pp=study.score(s, ref)["rmse_pp"],
        worst_contract=str(q.contract),
        worst_ttm=q.ttm,
        worst_strike=q.strike,
        worst_index=j,
        reference_seconds=perf_counter() - tic,
    )


def worker(key, r, solver):
    out = fit(r, solver)
    out.update(reference(r, out))
    return key, out


def path(r):
    return CACHE / (r["asset"] + "_" + r["date"] + ".json")


def validate(r, out):
    check(
        out["market"] == r["market"] and out["quotes"] == len(surface(r).selected),
        "Record mismatch",
    )
    x = np.array(out["x"])
    check(limits(r, x) == out["active_limits"], "K3 active")
    for start, old in zip(out["runs"], r["attempts"][-1]["runs"], strict=True):
        np.testing.assert_array_equal(start["initial"], extend(r, old["initial"]))
        limits(r, np.array(start["x"]))
    check(min(z["rmse_pp"] for z in out["runs"]) >= out["rmse_pp"] - 1.0e-9, "Wrong start")
    np.testing.assert_array_equal(out["runs"][out["winner"] - 1]["x"], x)
    gap = 100 * np.max(abs(np.array(out["iv"]) - out["reference_iv"]))
    check(abs(gap - out["reference_gap_pp"]) < 1.0e-10, "K4 gap")
    check(
        abs(out["half_life_days"] - 365 * math.log(2) / (x[2] + x[3] * x[1])) < 1.0e-10, "Half-life"
    )


def run_local(local=Locals.RUN, workers=14):
    top, records = load()
    print(sys.executable, svm.__file__, flush=True)
    check(
        all(
            os.environ.get(k) == "1"
            for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
        ),
        "Threads",
    )
    manifest = dict(
        hashes=hashes(), version=svm.__version__, numpy=np.__version__, solver=top["solver"]
    )
    CACHE.mkdir(exist_ok=True)
    file = CACHE / "inputs.json"
    if file.is_file():
        check(core.read(file) == manifest, "Inputs changed")
    else:
        write(file, manifest)
    check(len(set(path(r) for r in records.values())) == 38, "Duplicate keys")
    jobs = sorted(records.items(), key=lambda kv: -kv[1]["optimizer_s"])
    pending = [(k, r) for k, r in jobs if not path(r).is_file()]
    check(local != Locals.VERIFY or not pending, "Missing fits")
    begin = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(replay, records.values()))
        metrics = dict(zip(records, out, strict=True))
        print(
            "K1",
            len(out),
            "max RMSE gap",
            max(v["rmse_gap_pp"] for v in out),
            "pending",
            len(pending),
            flush=True,
        )
        if local == Locals.RUN:
            write(CACHE / "replay.json", metrics)
        futures = {pool.submit(worker, k, r, top["solver"]): k for k, r in pending}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                k, row = future.result()
                validate(records[k], row)
                write(path(records[k]), row)
                print(
                    i,
                    k,
                    "seconds",
                    round(perf_counter() - begin, 1),
                    "K2 gain",
                    round(row["improvement_pp"], 7),
                    "K4",
                    round(row["reference_gap_pp"], 8),
                    "success",
                    row["converged"],
                    flush=True,
                )
            except Exception:
                import traceback

                print("FAILED", futures[future], flush=True)
                traceback.print_exc()
    for k, r in records.items():
        row = core.read(path(r))
        validate(r, row)
    check(hashes() == manifest["hashes"], "Inputs changed during run")
    print("38 fits complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "verify"], nargs="?", default="run")
    parser.add_argument("--workers", type=int, default=14)
    a = parser.parse_args()
    run_local(Locals(a.action), a.workers)
