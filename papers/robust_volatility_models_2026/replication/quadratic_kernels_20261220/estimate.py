"""Full historical re-estimation of quadratic LogSV with three pricing kernels."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from ..own_speed_panel_20261220 import history as panel
from ..own_speed_panel_20261220.history import core, hf, study

HERE = Path(__file__).resolve().parent
RUN = HERE / "estimation.json"
ROOT = hf.REPO
BASE = "original"
MAIN = [BASE, "positive", "affine"]
FLOORS = {BASE: 0., "positive": .1, "affine": .1, "positive_low": .01, "affine_low": .01,
          "positive_high": 1., "affine_high": 1.}
ORDER = list(FLOORS)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False)+"\n", encoding="utf-8",
                   newline="\n")
    tmp.replace(path)


def file(case, spec):
    return HERE / "histories" / case["asset"] / case["date"] / (spec+".json")


def inputs():
    cases = panel.roster()
    meta = core.read(panel.MANIFEST)
    core.require(meta["inputs"] == panel.fingerprints(cases), "Input drift")
    files = [Path(__file__), Path(panel.__file__), panel.MANIFEST, Path(hf.original.__file__)]
    for case in cases.values():
        path = panel.output(case, "Quadratic")
        core.require(meta["outputs"][path.relative_to(ROOT).as_posix()] == core.digest(path), path)
        files.append(path)
    return cases, meta["inputs"] | hf.digests(files)


def unpack(x):
    """Keep the historical dynamics intact. Only the index generator receives the B shift."""
    p = hf.original.parameters(x[:9])
    shift = float(x[9]) if len(x) == 10 else 0.
    q = dict(A=p["A"], B=p["B"]+shift, C=p["historical_CQ"], beta=p["beta"],
             epsilon=p["epsilon"], v=p["v"], shift=shift, margin=x[5]/.20)
    return p, q


def evaluate(x, arrays, dt, nodes=301, steps=48, limits=(.004, 5.)):
    p, q = unpack(x)
    y, values = hf.original.vix_map(dict(p, B=q["B"]), q["C"], nodes, steps, limits)
    return hf.filter_path(hf.QUAD, *arrays, x[:9], y, values, hf.Z, hf.W, dt)


def configure(case, spec, median, previous):
    seeds, box, scale, fields = hf.design(case["asset"].lower(), hf.QUAD, median)
    floor = FLOORS[spec]
    affine = spec.startswith("affine")
    box = list(box)
    fields = list(fields)
    box[5] = (.20*floor, box[5][1])
    if affine:
        fields.append("B_Q_minus_B_P")
        box.append((None, None))
        scale = np.r_[scale, 5.]
        seeds = [list(seed)+[0.] for seed in seeds]
    starts = [("first", seeds[0]), ("second", seeds[1])]
    if spec != BASE:
        parent = spec.replace("affine", "positive") if affine else BASE
        start = previous[parent]["x"].copy()
        if affine:
            start.append(0.)
        start[5] = max(start[5], box[5][0])
        starts.append(("nested" if affine else "baseline", start))
        if spec not in MAIN:
            sibling = previous["affine" if affine else "positive"]["x"].copy()
            sibling[5] = max(sibling[5], box[5][0])
            starts.append(("main", sibling))
    return box, fields, scale, starts


def fit(label, case, sample, spec, previous):
    begin = perf_counter()
    meta, data, median, _, _ = sample
    pre = tuple(a[:-1] for a in data)
    year = 365 if case["asset"] == "BTC" else 252
    dt = 1/year
    box, fields, scale, starts = configure(case, spec, median, previous)
    bounds = np.array(box, dtype=float)/scale[:, None]

    def loss(u):
        path, ok = evaluate(u*scale, pre, dt)
        return -path[:, 2].mean() if ok and np.isfinite(path).all() else 1e8

    runs = []
    for source, start in starts:
        vec = np.array(start)/scale
        if any(np.array_equal(start, r["start"]) for r in runs):
            continue
        for attempt in range(2):
            tick = perf_counter()
            opt = dict(hf.OPTIONS)
            if attempt:
                opt.update(maxiter=650, maxls=60)
            res = minimize(loss, vec, method="L-BFGS-B", bounds=bounds, options=opt)
            x = res.x*scale
            runs.append(dict(source=source, start=(vec*scale).tolist(), x=x.tolist(),
                             mean_score=float(-res.fun), seconds=perf_counter()-tick,
                             iterations=res.nit, evaluations=res.nfev,
                             success=bool(res.success and res.fun < 1e8), message=str(res.message)))
            if runs[-1]["success"]:
                break
            vec = res.x
    ok_runs = [i for i, run in enumerate(runs) if run["success"]]
    core.require(len(ok_runs) >= 2, (label, spec, "Convergence", runs))
    j = max(ok_runs, key=lambda i: runs[i]["mean_score"])
    x = np.array(runs[j]["x"])
    path, ok = evaluate(x, data, dt)
    score = float(path[:-1, 2].mean())
    core.require(ok and abs(score-runs[j]["mean_score"]) < 1e-12, label)
    p, q = unpack(x)
    core.require(q["C"]-max(p["beta"], 0.) >= FLOORS[spec]-1e-12, spec)
    if spec == BASE:
        ref = core.read(panel.output(case, "Quadratic"))
        np.testing.assert_allclose(x, ref["runs"][ref["selected_start"]-1]["x"],
                                   atol=1e-8, rtol=1e-6)
        core.require(abs(score-ref["mean_score"]) < 1e-8, "Baseline likelihood")
    return dict(**meta, market=label, asset=case["asset"], model="Quadratic", spec=spec,
                year=year, floor=FLOORS[spec], fields=fields, bounds=box, scales=scale.tolist(),
                x=x.tolist(), runs=runs, selected_start=j+1, physical=p, pricing=q,
                mean_score=score, total_score=meta["n"]*score,
                prior_state=path[-2, :2].tolist(), closing_state=path[-1, :2].tolist(),
                max_excursion=float(path[:, 3].max()), seconds=perf_counter()-begin)


class Locals(Enum):
    MAIN = "main"
    ALL = "all"


def run_local(local=Locals.ALL, workers=10):
    cases, hashes = inputs()
    samples = panel.samples(cases)
    log = dict(inputs=hashes, environment=study.environment(), sessions=[], outputs={})
    if RUN.is_file():
        log = core.read(RUN)
        core.require(log["inputs"] == hashes, "Inputs changed")
    plan = MAIN if local == Locals.MAIN else ORDER
    start = perf_counter()
    session = dict(specs=plan, workers=workers, errors={}, completed=0, resumed=0)
    log["sessions"].append(session)
    save(RUN, log)
    key = next(iter(cases))
    warm = hf.design(cases[key]["asset"].lower(), hf.QUAD, samples[key][2])[0][0]
    evaluate(np.array(warm), samples[key][1], 1/252)
    previous = {k: {} for k in cases}
    with ThreadPoolExecutor(workers) as pool:
        for spec in plan:
            pending = {}
            for label, case in cases.items():
                path = file(case, spec)
                rel = path.relative_to(HERE).as_posix()
                if path.is_file():
                    row = core.read(path)
                    core.require(row["market"] == label and row["spec"] == spec and
                                 log["outputs"].get(rel, core.digest(path)) == core.digest(path),
                                 (spec, label))
                    log["outputs"][rel] = core.digest(path)
                    previous[label][spec] = row
                    session["resumed"] += 1
                else:
                    job = pool.submit(fit, label, case, samples[label], spec, previous[label])
                    pending[job] = (label, path, rel)
            for j, task in enumerate(as_completed(pending), 1):
                label, path, rel = pending[task]
                try:
                    r = task.result()
                    save(path, r)
                    log["outputs"][rel] = core.digest(path)
                    previous[label][spec] = r
                    session["completed"] += 1
                    if j % 5 == 0 or j == len(pending):
                        print(spec, j, "/", len(pending), label, round(perf_counter()-start, 1),
                              "s", flush=True)
                except Exception as exc:
                    session["errors"][rel] = repr(exc)
                    print("FAILED", rel, repr(exc), flush=True)
            session["seconds"] = perf_counter()-start
            save(RUN, log)
            core.require(not session["errors"], "Check estimation.json")
    print("Verified run records", len(log["outputs"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--stage", choices=["main", "all"], default="all")
    args = parser.parse_args()
    run_local(Locals(args.stage), args.workers)
