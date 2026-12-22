"""Re-estimate the 38-date panel. The initial 21 sessions update the filter but have zero score."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from ..own_speed_panel_20261220 import history as old

hf, core, design = old.hf, old.core, old.design
HERE = Path(__file__).resolve().parent
WARMUP = 21
RECORD = HERE / "historical_run.json"
MODELS = hf.MODELS


def dest(case, model):
    return HERE / "histories" / case["asset"].lower() / case["date"] / model / "history.json"


def estimate(asset, model, data, limited=True):
    """Original design, start coordinates, filtering and optimiser. Score only the common tail."""
    meta, full, level, _, dates = data
    pre = tuple(a[:-1] for a in full)
    n = len(dates)
    year = 365 if asset == "btc" else 252
    dt = 1 / year
    starts, box, scale, names = hf.design(asset, model, level)
    bounds = np.array(box, dtype=float) / scale[:, None]
    capped = model == hf.GARCH and limited
    if capped:
        bounds[1, 0] = 0.0
        bounds[2, 1] = np.sqrt(2 * hf.CAP * box[1][1]) / scale[2]

    def lower(v):
        return max(box[1][0], v**2 / (2 * hf.CAP))

    def decode(u):
        x = u * scale
        if capped:
            lo = lower(x[2])
            x[1] = lo + (box[1][1] - lo) * x[1] / scale[1]
        return x

    def objective(u):
        path, ok = hf.evaluate(model, pre, decode(u), dt)
        return -path[WARMUP:, 2].mean() if ok and np.isfinite(path).all() else 1e8

    runs = []
    for seed in starts:
        begin = perf_counter()
        u = np.array(seed) / scale
        if capped:
            lo = lower(seed[2])
            u[1] = (seed[1] - lo) / (box[1][1] - lo) * scale[1]
        core.require(objective(u) < 1e8, "Invalid start")
        res = minimize(objective, u, method="L-BFGS-B", bounds=bounds, options=hf.OPTIONS)
        runs.append(
            dict(
                start=seed,
                x=decode(res.x).tolist(),
                mean_nll=float(res.fun),
                success=bool(res.success and res.fun < 1e8),
                message=str(res.message),
                iterations=res.nit,
                evaluations=res.nfev,
                seconds=perf_counter() - begin,
            )
        )
    core.require(all(r["success"] for r in runs), runs)
    best = min(runs, key=lambda r: r["mean_nll"])
    x = np.array(best["x"])
    path, ok = hf.evaluate(model, full, x, dt)
    core.require(
        ok and np.isfinite(path).all() and len(path) == n + 1 and path[:, 3].max() == 0,
        "Invalid path",
    )
    scored = path[WARMUP:-1]
    avg = float(scored[:, 2].mean())
    np.testing.assert_allclose(avg, -best["mean_nll"], rtol=0, atol=1e-12)
    p = hf.parameters(model, x)
    checks = hf.crosscheck(model, p, x, full, dt, path, level)
    if "refined_score_gap" in checks:
        finer, ok = hf.evaluate(model, full, x, dt, fine=True)
        core.require(ok, "Refined grid")
        checks["refined_score_gap"] = float((finer[WARMUP:-1, 2] - scored[:, 2]).mean())
    speed = x[1] + x[2] if model == hf.QUAD else x[1]
    out = dict(
        **meta,
        year=year,
        model=MODELS[model],
        coordinate=hf.COORDS[model],
        warmup=WARMUP,
        score_start=str(dates[WARMUP].date()),
        n_scored=n - WARMUP,
        rv_scored=int(np.isfinite(pre[1][WARMUP:]).sum()),
        index_scored=int(np.isfinite(pre[2][WARMUP:]).sum()),
        median_index=level,
        optimizer_fields=names,
        bounds=box,
        scale=scale.tolist(),
        runs=runs,
        selected_start=runs.index(best) + 1,
        parameters=p,
        speed=speed,
        half_life=year * np.log(2) / speed,
        pricing_coefficient=hf.PRICING[model],
        mean_score=avg,
        prior_state=path[-2, :2].tolist(),
        closing_state=path[-1, :2].tolist(),
        max_grid_excursion=float(path[:, 3].max()),
        checks=checks,
        warmup_score_sum=float(path[:WARMUP, 2].sum()),
        diagnostics={},
    )
    if model == hf.HESTON:
        out["diagnostics"] = dict(
            predicted_nonpositive_mean=scored[:, 4].mean(),
            predicted_nonpositive_max=scored[:, 4].max(),
        )
    if model == hf.SIGNED:
        out["diagnostics"] = dict(
            filtered_negative_mean=hf.ndtr(-scored[:, 0] / np.sqrt(scored[:, 1])).mean(),
            filtered_negative_gh_mean=scored[:, 5].mean(),
        )
    if limited:
        out["stationary_rms_vol"] = hf.stationary_rms(model, p)
    if model == hf.GARCH:
        out["moment_usage"] = x[2] ** 2 / (2 * x[1])
        if limited:
            core.require(out["moment_usage"] <= hf.CAP + 1e-12, "GARCH moment")
            out["without_moment_cap"] = estimate(asset, model, data, False)
    return out


def one(label, case, sample, model):
    path = dest(case, model)
    if path.exists():
        return core.read(path)
    oldrow = core.read(old.output(case, model))
    h = estimate(case["asset"].lower(), MODELS.index(model), sample)
    h["market"] = label
    h["baseline_sha256"] = core.digest(old.output(case, model))
    for k in ("n", "end", "start", "date", "hashes", "mean_return", "median_index", "scale"):
        core.require(h[k] == oldrow[k], k)
    core.require([r["start"] for r in h["runs"]] == [r["start"] for r in oldrow["runs"]], model)
    path.parent.mkdir(parents=True, exist_ok=True)
    design.write_json(path, h)
    return h


def inputs(cases):
    before = core.read(old.MANIFEST)
    source = old.fingerprints(cases)
    # cb68368 changed only the two publication years in the LogSV module docstring.
    canonical = source.copy()
    key = "src/stochvolmodels/models/logsv/params.py"
    if source[key] != before["inputs"][key]:
        import hashlib

        raw = (hf.REPO / key).read_bytes()
        canonical[key] = hashlib.sha256(
            raw.replace(b"Rakhmonov (2023)", b"Rakhmonov (2024)")
        ).hexdigest()
    core.require(before["inputs"] == canonical, "Historical inputs changed")
    actual = hf.digests(old.output(c, m) for c in cases.values() for m in MODELS)
    core.require(actual == before["outputs"], "Baseline history changed")
    return source | actual | hf.digests([old.MANIFEST, Path(__file__)])


class Locals(Enum):
    FIT = "fit"
    VERIFY = "verify"


def run_local(local=Locals.FIT, workers=10):
    start = perf_counter()
    cases = old.roster()
    hashes = inputs(cases)
    if RECORD.exists():
        rec = core.read(RECORD)
        core.require(hashes == rec["inputs"], "Inputs changed since last run")
        for file, digest in rec.get("outputs", {}).items():
            core.require(core.digest(hf.REPO / file) == digest, file)
    elif local == Locals.FIT:
        rec = dict(
            inputs=hashes, sessions=[], warmup=WARMUP, projection_check=hf.projection_check()
        )
        design.write_json(RECORD, rec)
    else:
        raise FileNotFoundError(RECORD)
    if local == Locals.VERIFY:
        core.require(len(rec["outputs"]) == 266, "Missing histories")
        return
    data = old.samples(cases)
    tasklist = [
        (label, case, data[label], m)
        for m in ("Quadratic", "ThreeHalves", "Heston", "Gaussian", "Linear", "GARCH", "ExpOU")
        for label, case in cases.items()
    ]
    tasklist.sort(
        key=lambda x: -sum(r["seconds"] for r in core.read(old.output(x[1], x[-1]))["runs"])
    )
    errors = {}
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(one, *t): t[0] + "/" + t[-1] for t in tasklist}
        for i, fut in enumerate(as_completed(jobs), 1):
            try:
                fut.result()
            except Exception as exc:
                errors[jobs[fut]] = repr(exc)
                print("FAILED", jobs[fut], str(exc)[:300], flush=True)
            if i % 10 == 0:
                print(i, "of", len(jobs), round(perf_counter() - start, 1), "s", flush=True)
    rec["sessions"].append(dict(seconds=perf_counter() - start, workers=workers, errors=errors))
    rec["outputs"] = hf.digests((HERE / "histories").rglob("history.json"))
    design.write_json(RECORD, rec)
    core.require(len(rec["outputs"]) == 266 and not errors, list(errors))
    print("266 histories complete")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=10)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    run_local(Locals.VERIFY if args.verify else Locals.FIT, args.workers)
