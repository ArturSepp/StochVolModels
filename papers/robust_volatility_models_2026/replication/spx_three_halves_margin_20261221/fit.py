"""3/2 SPX replication with an inverse-gamma shape margin and native drift coefficients.

Run as a module. Optimisers use nonnegative slacks in c, and all pricing, filter
and verification calls receive native c in dV = (a V - c V**2)dt + nu V**1.5 dZ.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
from scipy.optimize import minimize

from stochvolmodels.models.three_halves.params import ThreeHalvesParams
from ..spx_three_halves_level_20261221 import fit as legacy, profile
from ..warmup_21_20261221 import history as h, calibrate as cal, compare as previous

HERE = Path(__file__).resolve().parent
BASE, REPO, OLD = h.HERE, h.hf.REPO, legacy.HERE
study, hf, core = cal.study, h.hf, h.core
read, write, check = core.read, h.design.write_json, core.require
NAME = legacy.NAME
MAIN = 0.05
TEST = 0.01
MARGINS = (MAIN, TEST)
WARM = h.WARMUP
DT = 1 / 252
P_FIELDS = ("c", "a", "nu", "rho", "c_Q", "log_RV_offset", "log_RV_noise", "log_VIX_noise")
Q_FIELDS = ("initial_vol", "c", "rho", "volvol")
SOURCE = HERE / "inputs.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def directory(delta):
    return HERE / f"shape_{2 + delta:.2f}".replace(".", "_")


def location(delta, label, stage):
    return directory(delta) / stage / (label + ".json")


def lower_c(nu, delta, rho=None):
    """Sufficient moment slack, plus the true-martingale condition when pricing."""
    bound = 0.5 * delta * nu**2
    return bound if rho is None else max(bound, rho * nu - 0.5 * nu**2)


def metrics(a, c, nu):
    alpha = 2 + 2 * c / nu**2
    mean = a / (c + 0.5 * nu**2)
    return dict(
        alpha=alpha,
        rms=np.sqrt(mean),
        cv_variance=1 / np.sqrt(alpha - 2),
        second_moment=mean**2 * (1 + 1 / (alpha - 2)),
        implied_level=np.sqrt(a / c),
    )


def sources():
    items, hashes = legacy.input_set()
    record = read(OLD / "run_record.json")
    check(record.pop("payload_sha256") == hf.payload_hash(record), "Level sensitivity manifest")
    for k, d in (record["inputs"] | record["outputs"]).items():
        check(core.digest(REPO / k) == d, k)
    hashes.update(record["inputs"] | record["outputs"])
    hashes.update(
        hf.digests(
            [
                Path(__file__),
                Path(previous.__file__),
                OLD / "run_record.json",
                Path(profile.__file__),
                Path(legacy.__file__),
                REPO / "src/stochvolmodels/models/three_halves/factor.py",
            ]
        )
    )
    return items, hashes


def history_path(x, initial, arrays, points=301):
    p = dict(zip(P_FIELDS, x, strict=True))
    y, curve = hf.three_halves_map(p, points)
    series, ok = profile.direct_path(x, initial, *arrays, y, curve, hf.Z, hf.W)
    return series if ok else None


def estimate(label, base, data, delta, map_delta=None):
    """Keep a common pre-cutoff median-VIX prior, search separately over c_P and c_Q."""
    if map_delta is None:
        map_delta = delta
    meta, full, median, _, dates = data
    arrays = tuple(q[:-1] for q in full)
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
    old = profile.path(profile.native(base), median, arrays)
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
    # Compare the total scores to the original projected filter with the implied L.
    # Its prior differs but has washed out before the scored period.
    compat = x.copy()
    compat[0] = phys["implied_level"]
    compat[4] = x[4] - max(hf.LOW, x[3] * x[2] - 0.5 * x[2] ** 2)
    alternate, valid = hf.evaluate(hf.THREE, arrays, compat, DT)
    check(valid, label)
    gap = np.max(abs(alternate[WARM:, 2] - path[WARM:, 2:].sum(axis=1)))
    check(gap < 1e-7, (label, gap))
    return dict(
        **meta,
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
        half_life=252 * np.log(2) / x[1],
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


def historical(delta, label, base, data):
    file = location(delta, label, "history")
    if not file.exists():
        r = estimate(label, base, data, delta)
        write(file, r)
    r = read(file)
    check(
        r["margin"] == r["map_margin"] == delta
        and r["market"] == label
        and r["date"] == base["date"],
        label,
    )
    print(
        "History",
        label,
        delta,
        "a %.5f c %.5f cQ %.5f gain %.4f"
        % (r["speed"], r["parameters"]["c"], r["parameters"]["c_Q"], r["gain"]),
        flush=True,
    )
    return r, core.digest(file)


def parameters(model, physical, x):
    check(model == NAME, model)
    s, c, rho, nu = map(float, x)
    return ThreeHalvesParams(v0=s * s, a=physical["kappa"], c=c, rho=rho, volvol=nu)


def decode(d, y):
    """Bounded c slack with near-unit derivative. Retain the far upper limit on c."""
    x = y.copy()
    bound = lower_c(x[3], d["margin"], x[2])
    upper = d["bounds"][1][1]
    x[1] = bound + y[1] * (1 - bound / upper)
    return x


def option_starts(d, old_starts):
    seeds = []
    upper = d["bounds"][1][1]
    for start in old_starts:
        y = np.array(start, dtype=float)
        c = d["physical"]["kappa"] / y[1] ** 2
        floor = lower_c(y[3], d["margin"], y[2])
        y[1] = max(0.0, (c - floor) / (1 - floor / upper))
        seeds.append(y)
    return seeds


def validate(r, delta, history, sha, base):
    key = r["market"] + "/" + NAME
    p = r["parameters"]
    check(r["own_speed"] == history["speed"] == p["a"] and r["history_sha256"] == sha, key)
    check(
        r["status"] == "validated"
        and r["shape"]
        and r["method"] == "Analytical"
        and r["margin"] == delta,
        key,
    )
    for i in [0, 2, 3]:
        check(all(r["bounds"][j][i] == base["bounds"][j][i] for j in (0, 1)), key)
    check(
        r["quotes"] == base["quotes"]
        and r["date"] == history["date"]
        and history["end"] < r["date"],
        key,
    )
    check(r["fields"] == list(Q_FIELDS) and vars(parameters(NAME, r["physical"], r["x"])) == p, key)
    check(
        r["max_gap_pp"] < h.design.TOL and all(run["success"] for run in r["attempts"][-1]["runs"]),
        key,
    )
    check(p["c"] >= lower_c(p["volvol"], delta, p["rho"]) - 1e-11, key)
    m = metrics(p["a"], p["c"], p["volvol"])
    np.testing.assert_allclose(
        [r["stationary_rms_vol"], r["moments"][1]],
        [m["rms"], m["second_moment"]],
        rtol=1e-9,
        atol=1e-11,
    )
    previous.metrics(core.surface(study.HERE, r["market"]), r)


def option(delta, key, base, history, sha):
    """Use worker-local adapters to retain the panel solver, grids, independent prices and quotes."""
    label = key.split("/")[0]
    f = location(delta, label, "options")
    if not f.exists():
        source = study.cases()[label]
        physical = dict(
            source["physical"],
            kappa=history["speed"],
            theta=read(h.old.BASE)["fits"][key]["physical"]["theta"],
        )
        with patch.dict(study.cases(), {label: dict(source, physical=physical)}):
            d = study.details(key)
            starts = study.seeds(d)
        check(d["bounds"] == base["bounds"], key)
        d["physical"] = {"kappa": history["speed"]}
        d.update(margin=delta, fields=list(Q_FIELDS))
        # Drop L<=5. Only the opposite safety limit L>=0.01 remains, in c units.
        d["bounds"][1][1] = history["speed"] / base["bounds"][0][1] ** 2
        d["bounds"][0][1] = 0.0
        seeds = option_starts(d, starts)
        with ExitStack() as stack:
            for obj, name, func in [
                (core, "parameters", parameters),
                (core, "fields", lambda m: Q_FIELDS),
                (study, "details", lambda *args: d),
                (study, "seeds", lambda details: seeds),
                (study, "decode", decode),
            ]:
                stack.enter_context(patch.object(obj, name, func))
            raw = study.calibrate(key, free=False)
            check(raw["status"] == "validated", (key, raw["attempts"][-1].get("error")))
            priced = cal.reprice.reprice(raw)
            r = cal.reprice.report_record(raw, priced)
        p = r["parameters"]
        moments = metrics(p["a"], p["c"], p["volvol"])
        if moments["alpha"] - 2 - delta <= 1e-7:
            r["active_limits"]["alpha.lower"] = "moment"
        r.update(
            own_speed=history["speed"],
            history_sha256=sha,
            history_parameters=history["parameters"],
            shape=priced["shape"],
            width_used=priced["width_used"],
            stationary=moments,
            max_gap_pp=max(r["reference_gap_pp"], r["grid_gap_pp"]),
        )
        try:
            validate(r, delta, history, sha, base)
        except Exception:
            write(f.with_suffix(".candidate"), r)
            raise
        write(f, r)
    r = read(f)
    validate(r, delta, history, sha, base)
    return r


class Locals(Enum):
    ALL = "all"
    HISTORY = "history"
    VERIFY = "verify"


def run_local(local=Locals.ALL, workers=18):
    start = perf_counter()
    env = study.environment()
    check(set(env["threads"].values()) == {"1"}, "Limit numerical threads")
    jobs, hashes = sources()
    if SOURCE.exists():
        check(read(SOURCE) == hashes, "Source changed")
    else:
        check(local != Locals.VERIFY, "Missing input record")
        write(SOURCE, hashes)
    if local == Locals.VERIFY:
        record = read(HERE / "fit_record.json")
        for file, sha in record["outputs"].items():
            check(core.digest(REPO / file) == sha, file)
        check(len(record["outputs"]) == 37, "Fit coverage")
        return
    begin = utc()
    samples = h.old.samples(legacy.cases())
    for delta in MARGINS:
        for stage in ("history", "options"):
            (directory(delta) / stage).mkdir(parents=True, exist_ok=True)
    keys = sorted(jobs, key=lambda k: -jobs[k][0]["optimizer_s"])
    histories = {}
    with ThreadPoolExecutor(max_workers=min(10, workers)) as pool:
        pending = {
            (delta, k): pool.submit(
                historical, delta, k.split("/")[0], jobs[k][1], samples[k.split("/")[0]]
            )
            for k in keys
            for delta in MARGINS
        }
        for item, fut in pending.items():
            histories[item] = fut.result()
    split = perf_counter()
    if local == Locals.HISTORY:
        return
    errors = {}
    print("Calibrating", len(histories), "surfaces across margins", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {
            pool.submit(option, delta, key, jobs[key][0], *histories[delta, key]): (delta, key)
            for key in keys
            for delta in MARGINS
        }
        for task in as_completed(tasks):
            try:
                r = task.result()
                print(
                    tasks[task],
                    "RMSE %.6f alpha %.6f %.1f s"
                    % (r["rmse_pp"], r["stationary"]["alpha"], perf_counter() - split),
                    flush=True,
                )
            except Exception as exc:
                errors[str(tasks[task])] = repr(exc)
                print("FAILED", tasks[task], repr(exc)[:450], flush=True)
    check(not errors, errors)
    check(sources()[1] == hashes, "Inputs changed")
    files = [SOURCE, *HERE.glob("shape_*/*/*.json")]
    check(len(files) == 37, "Case count")
    write(
        HERE / "fit_record.json",
        dict(
            started=begin,
            finished=utc(),
            workers=workers,
            environment=env,
            seconds=dict(history=split - start, options=perf_counter() - split),
            inputs=hashes,
            outputs=hf.digests(files),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=[s.value for s in Locals], nargs="?", default="all")
    cli.add_argument("--workers", type=int, default=18)
    args = cli.parse_args()
    run_local(Locals(args.task), args.workers)
