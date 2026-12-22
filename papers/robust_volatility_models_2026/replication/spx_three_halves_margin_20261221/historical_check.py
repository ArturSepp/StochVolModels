"""Compare the two historical margins against level caps and a physical-only control."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd

from .fit import (
    HERE,
    BASE,
    OLD,
    NAME,
    h,
    hf,
    core,
    legacy,
    check,
    read,
    write,
    estimate,
    metrics,
    history_path,
    location,
    P_FIELDS,
    MARGINS,
    MAIN,
    WARM,
    SOURCE,
    sources,
)

CAPS = (0.75, 2.5, 5.0)


def key(delta):
    return f"α ≥ {2 + delta:.2f}"


def cap_name(cap):
    return f"L ≤ {cap:.2f}"


def read_frame(p):
    return pd.read_csv(p, float_precision="round_trip")


def control(t):
    label, base, data, delta = t
    r = estimate(label, base, data, delta, map_delta=0.0)
    print(label, delta, "P-only", round(r["gain"], 4), flush=True)
    return r


def on_boundary(s):
    return abs(s) < 1e-7


def channels(delta, label, r, data):
    x = np.array([r["parameters"][k] for k in P_FIELDS])
    arrays = tuple(q[:-1] for q in data[1])

    def score(y):
        return history_path(y, r["prior_vol"], arrays)[WARM:, 2:].sum(axis=0)

    fitted = score(x)
    # Increasing one coefficient alone from its lower limit is feasible.
    slopes = []
    for j in [0, 4]:
        y = x.copy()
        y[j] += 0.01
        slopes.append((score(y) - fitted) / 0.01)
    return dict(
        market=label,
        margin=delta,
        **{
            prefix + "_" + key: val
            for prefix, d in zip(["c", "cQ"], slopes, strict=True)
            for key, val in zip(["return", "RV", "VIX", "total"], [*d, d.sum()], strict=True)
        },
    )


def run_local(workers=4):
    start = perf_counter()
    jobs, hashes = sources()
    check(hashes == read(SOURCE), "Different sources")
    samples = h.old.samples(legacy.cases())
    tasks = [
        (label, jobs[label + "/" + NAME][1], data, d)
        for label, data in samples.items()
        for d in MARGINS
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        controls = list(pool.map(control, tasks))
    write(HERE / "physical_controls.json", controls)
    old = read_frame(OLD / "history_comparison.csv")
    historical = read_frame(BASE / "historical.csv")
    source_hash = read(BASE / "run_record.json")["inputs"]
    file = BASE / "historical.csv"
    check(
        core.digest(file) == source_hash[file.relative_to(hf.REPO).as_posix()],
        "Warm-up history panel",
    )
    results = []
    slopes = []
    inputs = [Path(__file__), file, BASE / "run_record.json", SOURCE]
    for i, (label, base, data, delta) in enumerate(tasks):
        path = location(delta, label, "history")
        inputs.append(path)
        fitted = read(path)
        slopes.append(channels(delta, label, fitted, data))
        others = historical[(historical.market == label) & (historical.model != NAME)].new_score
        check(len(others) == 6 and others.notna().all(), "Historical ranking")

        def row(scenario, p, score, costs, physical, index_floor):
            m = metrics(p["a"], p["c"], p["nu"])
            q = metrics(p["a"], p["c_Q"], p["nu"])
            np.testing.assert_allclose(
                (score - base["mean_score"]) * base["n_scored"], sum(costs), rtol=0, atol=1e-8
            )
            results.append(
                dict(
                    market=label,
                    date=base["date"],
                    case=scenario,
                    margin=physical,
                    index_margin=index_floor,
                    **p,
                    **m,
                    alpha_map=q["alpha"],
                    c_bind=bool(physical and on_boundary(m["alpha"] - 2 - physical)),
                    map_bind=bool(index_floor and on_boundary(q["alpha"] - 2 - index_floor)),
                    mean_score=score,
                    scored=base["n_scored"],
                    log_gain=sum(costs),
                    rank=1 + int((others > score).sum()),
                    half_life=252 * np.log(2) / p["a"],
                    return_gain=costs[0],
                    rv_gain=costs[1],
                    vix_gain=costs[2],
                )
            )

        if delta == MAIN:
            for cap in CAPS:
                r = old[(old.market == label) & (old.cap == cap)].iloc[0]
                row(
                    cap_name(cap),
                    {k: r[k] for k in P_FIELDS},
                    r.score,
                    [r["return"], r.rv_given_return, r.vix_given_both],
                    0.0,
                    0.0,
                )
        for prefix, r in [("", fitted), ("P only, ", controls[i])]:
            check(
                r["margin"] == delta
                and r["market"] == label
                and r["map_margin"] == (0.0 if prefix else delta),
                label,
            )
            row(
                prefix + key(delta),
                r["parameters"],
                r["mean_score"],
                r["components"],
                delta,
                r["map_margin"],
            )
    table = pd.DataFrame(results)
    check(len(table) == 63 and not table.duplicated(["market", "case"]).any(), "Scenarios")
    table.to_csv(HERE / "history_comparison.csv", index=False)
    pd.DataFrame(slopes).to_csv(HERE / "boundary_scores.csv", index=False)
    average = table.groupby("case", sort=False)[
        [
            "a",
            "c",
            "c_Q",
            "nu",
            "rho",
            "rms",
            "alpha",
            "alpha_map",
            "second_moment",
            "cv_variance",
            "rank",
            "log_gain",
            "return_gain",
            "rv_gain",
            "vix_gain",
        ]
    ].mean()
    average.to_csv(HERE / "history_means.csv")
    print(average.round(6).to_string(), flush=True)
    outputs = [
        HERE / n
        for n in [
            "history_comparison.csv",
            "history_means.csv",
            "physical_controls.json",
            "boundary_scores.csv",
        ]
    ]
    write(
        HERE / "history_checks.json",
        dict(
            seconds=perf_counter() - start, inputs=hf.digests(inputs), outputs=hf.digests(outputs)
        ),
    )


if __name__ == "__main__":
    run_local()
