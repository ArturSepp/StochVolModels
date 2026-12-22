"""Extend the frozen 2.01 SPX experiment to GLD, TLT and BTC. Use 365 days for BTC."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from enum import Enum
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from numba import njit
from scipy.optimize import minimize

from ..spx_three_halves_margin_20261221 import fit as spx
from ..spx_three_halves_margin_20261221.fit import (
    cal,
    h,
    core,
    hf,
    study,
    NAME,
    BASE,
    REPO,
    WARM,
    P_FIELDS,
    metrics,
    lower_c,
    check,
    read,
    write,
    utc,
    previous,
)

HERE = Path(__file__).resolve().parent
DELTA = 0.01
INPUTS = HERE / "inputs.json"
RECORD = HERE / "fit_record.json"
ASSETS = {"SPX": 9, "GLD": 9, "TLT": 10, "BTC": 10}


def location(delta, label, stage):
    check(delta == DELTA, label)
    return HERE / stage / (label + ".json")


def case_file(label, stage):
    return location(DELTA, label, stage)


def start_file(label, i):
    return case_file(label + f"_{i}", "starts")


def sources():
    original = read(BASE / "run_record.json")
    check(original.pop("payload_sha256") == hf.payload_hash(original), "Warm-up checksum")
    before = read(spx.HERE / "run_record.json")
    check(before.pop("payload_sha256") == hf.payload_hash(before), "SPX checksum")
    for path, digest in (before["inputs"] | before["outputs"]).items():
        check(core.digest(REPO / path) == digest, path)
    jobs, cal_inputs = cal.roster()
    cases = h.old.roster()
    check(Counter(c["asset"] for c in cases.values()) == ASSETS, "Roster")
    selected = {label: jobs["fits", label + "/" + NAME] for label in cases}
    warm_hist = read(h.RECORD)
    warm_cal = read(cal.LOG)
    check(core.digest(BASE / "fits.json") == warm_cal["result_sha256"], "Warm-up option fits")
    hashes = hf.digests(
        [
            Path(__file__),
            Path(spx.__file__),
            BASE / "fits.json",
            BASE / "run_record.json",
            BASE / "historical.csv",
            BASE / "model_summary.csv",
            h.RECORD,
            cal.LOG,
            spx.HERE / "run_record.json",
            Path(previous.__file__),
            *[h.dest(c, NAME) for c in cases.values()],
        ]
    )
    hashes.update(h.old.fingerprints(cases) | cal_inputs)
    baseline = (
        warm_hist["inputs"]
        | warm_hist["outputs"]
        | warm_cal["inputs"]
        | original["inputs"]
        | original["outputs"]
    )
    for path, digest in list(hashes.items()):
        if path in baseline:
            check(baseline[path] == digest, path)
    for label, c in cases.items():
        if c["asset"] == "SPX":
            for stage in ["history", "options"]:
                path = spx.location(DELTA, label, stage)
                hashes.update(hf.digests([path]))
    return cases, selected, hashes


@njit(nogil=True)
def direct_path(x, initial, ret, rv, iv, grid, mapping, nodes, weights, dt):
    """Three-halves projection in log V. Separate initial scale, c and the three log scores.

    The joint return and realised-variance density is split by the probability chain rule.
    The sequential filter and the quadrature weights are unchanged. Verify this identity
    against every original daily projection before using the limiting parameterisation.
    """
    c, a, nu, rho, _, offset, sr, si = x
    m, var = 2 * np.log(initial), 0.70**2
    logw = np.log(weights)
    series = np.zeros((len(ret), 5))
    for i in range(len(ret)):
        state = m + np.sqrt(var) * nodes
        v = np.exp(state)
        mu = state + (a - (c + 0.5 * nu**2) * v) * dt + rho * nu * ret[i]
        logp = logw - 0.5 * (np.log(2 * np.pi * dt) + state + ret[i] ** 2 / (dt * v))
        top = logp.max()
        rscore = top + np.log(np.exp(logp - top).sum())
        if np.isfinite(rv[i]):
            logp -= 0.5 * (
                np.log(2 * np.pi * sr**2) + ((rv[i] - np.log(dt) - state - offset) / sr) ** 2
            )
        top = logp.max()
        w = np.exp(logp - top)
        joint = top + np.log(w.sum())
        w /= w.sum()
        m = np.sum(w * mu)
        var = nu**2 * (1 - rho * rho) * dt * np.sum(w * v) + np.sum(w * (mu - m) ** 2)
        if not np.isfinite(m + var) or abs(m) > 15 or var <= 0:
            return series, False
        vscore = 0.0
        if np.isfinite(iv[i]):
            z = m + np.sqrt(var) * nodes
            if z.min() < grid[0] or z.max() > grid[-1]:
                return series, False
            mapped = np.interp(z, grid, mapping)
            expected = np.sum(weights * mapped)
            diff = iv[i] - expected
            vy = si**2 + np.sum(weights * (mapped - expected) ** 2)
            cov = np.sum(weights * (mapped - expected) * (z - m))
            m += cov * diff / vy
            var -= cov**2 / vy
            vscore = -0.5 * (np.log(2 * np.pi * vy) + diff**2 / vy)
        if not np.isfinite(m + var + joint + vscore) or var <= 0:
            return series, False
        series[i, 0] = m
        series[i, 1] = var
        series[i, 2] = rscore
        series[i, 3] = joint - rscore
        series[i, 4] = vscore
    return series, True


def estimate(label, base, data, delta, map_delta=None):
    """Keep a common pre-cutoff median-VIX prior, search separately over c_P and c_Q."""
    if map_delta is None:
        map_delta = delta
    meta, full, median, _, dates = data
    arrays = tuple(q[:-1] for q in full)
    year = base["year"]
    dt = 1 / year
    check(year == (365 if meta["case"] == "btc" else 252), label)

    def history_path(x, initial, arrays, points=301):
        p = dict(zip(P_FIELDS, x, strict=True))
        y, curve = hf.three_halves_map(p, points)
        series, ok = direct_path(x, initial, *arrays, y, curve, hf.Z, hf.W, dt)
        return series if ok else None

    check(
        meta["hashes"] == base["hashes"] and len(dates) == base["n"] and base["warmup"] == WARM,
        label,
    )
    scale = np.array(base["scale"])
    scale[0] = 10.0
    scale[4] = 10.0
    bounds = np.array(base["bounds"], float) / scale[:, None]
    bounds[0] = bounds[4] = (0, np.inf)

    def decoding(s):
        x = scale * s
        x[0] += lower_c(x[2], delta)
        x[4] += max(hf.LOW, lower_c(x[2], map_delta, x[3]))
        return x

    def objective(u):
        path = history_path(decoding(u), median, arrays)
        if path is None:
            return 1.0e8
        return -float(path[WARM:, 2:].sum(axis=1).mean())

    trials = []
    start = perf_counter()
    for prior in base["runs"]:
        seed = np.array(prior["start"])
        old = hf.parameters(hf.THREE, seed)
        seed[0] = max(0.0, old["c"] - lower_c(seed[2], delta))
        seed[4] = max(0.0, old["c_Q"] - max(hf.LOW, lower_c(seed[2], map_delta, seed[3])))
        u = seed / scale
        res = minimize(
            objective,
            u,
            bounds=bounds,
            method="L-BFGS-B",
            options=dict(hf.OPTIONS, gtol=1e-7, ftol=1.0e-12),
        )
        trials.append(
            dict(
                start=decoding(u),
                x=decoding(res.x),
                score=-float(res.fun),
                success=bool(res.success and res.fun < 1e8),
                message=str(res.message),
                nfev=res.nfev,
            )
        )
    check(all(r["success"] for r in trials), (label, trials))
    best = max(trials, key=lambda r: r["score"])
    x = best["x"]
    p = dict(zip(P_FIELDS, x, strict=True))
    path = history_path(x, median, arrays)
    fine = history_path(x, median, arrays, 601)
    v = spx.legacy.coordinate(base)
    old = history_path(np.array([base["parameters"][k] for k in P_FIELDS]), v[0], arrays)
    original, ok = hf.evaluate(hf.THREE, arrays, v, dt)
    check(ok, label)
    replay_gap = float(np.max(abs(original[:, 2] - old[:, 2:].sum(axis=1))))
    check(replay_gap < 1e-7, (label, replay_gap))
    check(path is not None and fine is not None and old is not None, label)
    n = len(dates) - WARM
    np.testing.assert_allclose(old[WARM:, 2:].sum() / n, base["mean_score"], atol=1e-10, rtol=0)
    scores = path[WARM:, 2:].sum(axis=0)
    diff = (path[WARM:, 2:] - old[WARM:, 2:]).sum(axis=0)
    np.testing.assert_allclose(scores.sum() / n, best["score"], atol=1e-11, rtol=0)
    y, mapping = hf.three_halves_map(p, 301)
    map_gap = max(
        abs(np.interp(2 * np.log(s), y, mapping) - hf.independent_map(hf.THREE, p, s))
        for s in (0.5 * median, median, 3 * median)
    )
    check(map_gap < 5e-5, (label, map_gap))
    phys = metrics(x[1], x[0], x[2])
    q = metrics(x[1], x[4], x[2])
    check(
        phys["alpha"] >= 2 + delta - 1e-12
        and q["alpha"] >= 2 + map_delta - 1e-12
        and x[4] + 0.5 * x[2] ** 2 >= x[2] * x[3],
        label,
    )
    np.testing.assert_allclose(phys["rms"], hf.stationary_rms(hf.THREE, p), rtol=1e-12)
    # Separate the exact same-prior implementation check from any residual prior effect.
    compat = x.copy()
    compat[0] = phys["implied_level"]
    compat[4] = x[4] - max(hf.LOW, x[3] * x[2] - 0.5 * x[2] ** 2)
    alternate, valid = hf.evaluate(hf.THREE, arrays, compat, dt)
    check(valid, label)
    matched = history_path(x, compat[0], arrays)
    gap = np.max(abs(alternate[WARM:, 2] - matched[WARM:, 2:].sum(axis=1)))
    prior_change = float((path[WARM:, 2:] - matched[WARM:, 2:]).sum())
    check(gap < 1e-7, (label, gap))
    return dict(
        **meta,
        year=year,
        replay_gap=replay_gap,
        prior_change=prior_change,
        market=label,
        model=NAME,
        margin=delta,
        map_margin=map_delta,
        warmup=WARM,
        score_start=base["score_start"],
        n_scored=n,
        prior_vol=median,
        parameters=p,
        fields=P_FIELDS,
        speed=x[1],
        half_life=year * np.log(2) / x[1],
        stationary=phys,
        index_stationary=q,
        log_score=scores.sum(),
        gain=diff.sum(),
        components=diff,
        mean_score=best["score"],
        fine_change=(fine[WARM:, 2:] - path[WARM:, 2:]).sum(),
        max_daily_gap=gap,
        map_gap=map_gap,
        runs=trials,
        seconds=perf_counter() - start,
    )


def history_one(label, base, data):
    path = case_file(label, "history")
    if not path.exists():
        r = estimate(label, base, data, DELTA)
        write(path, r)
    r = read(path)
    check(r["date"] == base["date"] and r["year"] == base["year"] and r["margin"] == DELTA, label)
    check(
        r["map_margin"] == DELTA and r["market"] == label and r["hashes"] == base["hashes"], label
    )
    return r, core.digest(path)


def prepare(label, old, hist):
    key = label + "/" + NAME
    source = study.cases()[label]
    phys = dict(
        source["physical"],
        kappa=hist["speed"],
        theta=read(h.old.BASE)["fits"][key]["physical"]["theta"],
    )
    with patch.dict(study.cases(), {label: dict(source, physical=phys)}):
        d = study.details(key)
        starts = study.seeds(d)
    check(d["bounds"] == old["bounds"], key)
    d["physical"] = {"kappa": hist["speed"]}
    d.update(margin=DELTA, fields=list(spx.Q_FIELDS))
    d["bounds"][1][1] = hist["speed"] / old["bounds"][0][1] ** 2
    d["bounds"][0][1] = 0.0
    seeds = spx.option_starts(d, starts)
    n, width, _ = study.grids(d, spx.decode(d, seeds[0]))
    return d, seeds, n, width


def single(label, i, old, hist, sha):
    """Schedule the two original starts independently. Checkpoint before expensive validations."""
    p = start_file(label, i)
    if not p.exists():
        d, seeds, n, width = prepare(label, old, hist)
        surf = core.surface(study.HERE, label)
        with (
            patch.object(core, "parameters", spx.parameters),
            patch.object(study, "decode", spx.decode),
            patch.object(study, "seeds", lambda _: [seeds[i]]),
        ):
            run = study.optimise(d, surf, n, width, 44)[0]
        write(p, dict(run=run, history=sha, degree=n, width=width, order=44))
    row = read(p)
    check(row["history"] == sha, label)
    return row["run"]["nfev"], row["run"]["success"]


def finalise(label, old, hist, sha):
    original = study.optimise

    def collect(d, s, n, width, order):
        if order != 44:
            return original(d, s, n, width, order)
        starts = study.seeds(d)
        runs = []
        for i in range(2):
            item = read(start_file(label, i))
            check(
                (item["degree"], item["width"], item["order"], item["history"])
                == (n, width, order, sha),
                label,
            )
            run = item["run"]
            np.testing.assert_array_equal(spx.decode(d, starts[i]), run["initial"])
            for k in ("initial", "x"):
                run[k] = np.array(run[k])
            runs.append(run)
        return runs

    with patch.object(study, "optimise", collect), patch.object(spx, "location", location):
        result = spx.option(DELTA, label + "/" + NAME, old, hist, sha)
    return result["rmse_pp"]


def reuse(label, old):
    hp = spx.location(DELTA, label, "history")
    op = spx.location(DELTA, label, "options")
    spx.validate(read(op), DELTA, read(hp), core.digest(hp), old)
    for source, stage in [(hp, "history"), (op, "options")]:
        target = case_file(label, stage)
        if not target.exists():
            target.write_bytes(source.read_bytes())
        check(core.digest(target) == core.digest(source), label)


class Locals(Enum):
    FIT = "fit"
    VERIFY = "verify"


def run_local(local=Locals.FIT, workers=18):
    begin = utc()
    start = perf_counter()
    env = study.environment()
    check(set(env["threads"].values()) == {"1"}, "Limit BLAS threads")
    cases, jobs, hashes = sources()
    if INPUTS.exists():
        check(read(INPUTS) == hashes, "Frozen inputs changed")
    else:
        check(local == Locals.FIT, "Missing record")
        write(INPUTS, hashes)
    if local == Locals.VERIFY:
        record = read(RECORD)
        check(record["inputs"] == hashes and len(record["outputs"]) == 135, "Coverage")
        for name, digest in record["outputs"].items():
            check(core.digest(REPO / name) == digest, name)
        return
    for stage in ("history", "starts", "options"):
        (HERE / stage).mkdir(exist_ok=True)
    pending = {k: c for k, c in cases.items() if c["asset"] != "SPX"}
    for label in set(cases) - set(pending):
        reuse(label, jobs[label][0])
    samples = h.old.samples(pending)
    print("SPX fits verified. Non-SPX sample count", len(samples), flush=True)
    errors = {}
    histories = {}
    with ThreadPoolExecutor(max_workers=min(10, workers)) as pool:
        tasks = {pool.submit(history_one, k, jobs[k][1], samples[k]): k for k in pending}
        for fut in as_completed(tasks):
            k = tasks[fut]
            try:
                histories[k] = fut.result()
                r = histories[k][0]
                print(
                    k,
                    "a %.5f c %.5f gain %.5f" % (r["speed"], r["parameters"]["c"], r["gain"]),
                    flush=True,
                )
            except Exception as exc:
                errors[k] = repr(exc)
                print("HISTORY FAILED", k, repr(exc)[:420], flush=True)
    split = perf_counter()
    old = read(BASE / "fits.json")["fits"]
    work = [(k, i) for k in histories for i in range(2)]
    work.sort(
        key=lambda pair: -old[pair[0] + "/" + NAME]["attempts"][-1]["runs"][pair[1]]["seconds"]
    )
    print("Scheduled", len(work), "starts", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        starts = {pool.submit(single, k, i, jobs[k][0], *histories[k]): (k, i) for k, i in work}
        done = Counter()
        validating = {}
        for j, fut in enumerate(as_completed(starts), 1):
            k, i = starts[fut]
            try:
                n, success = fut.result()
                done[k] += 1
                print(j, k, i, n, success, "%.1fs" % (perf_counter() - split), flush=True)
                if done[k] == 2:
                    validating[pool.submit(finalise, k, jobs[k][0], *histories[k])] = k
            except Exception as exc:
                errors[k] = repr(exc)
                print("START FAILED", k, i, repr(exc)[:500], flush=True)
        for fut in as_completed(validating):
            k = validating[fut]
            try:
                print("Checked", k, "%.6f" % fut.result(), flush=True)
            except Exception as exc:
                errors[k] = repr(exc)
                print("CHECK FAILED", k, repr(exc)[:500], flush=True)
    check(not errors, errors)
    check(sources()[2] == hashes, "Inputs changed")
    outputs = hf.digests([INPUTS, *HERE.glob("*/*.json")])
    check(len(outputs) == 135, "38 history, 38 options and 58 starts")
    write(
        RECORD,
        dict(
            started=begin,
            finished=utc(),
            inputs=hashes,
            outputs=outputs,
            environment=env,
            workers=workers,
            margin=DELTA,
            seconds=dict(history=split - start, option_stage=perf_counter() - split),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", nargs="?", choices=[c.value for c in Locals], default="fit")
    cli.add_argument("--workers", type=int, default=18)
    args = cli.parse_args()
    run_local(Locals(args.task), args.workers)
