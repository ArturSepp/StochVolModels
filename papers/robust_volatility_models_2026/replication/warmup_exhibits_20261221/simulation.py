"""Conditional Monte Carlo on the archived warm-up fits. No estimation or option optimisation."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import pandas as pd

from ..own_speed_exhibits_20261220 import revalidate as rv, refine, results

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
BASE = HERE.parent / "warmup_21_20261221"
OUT = HERE / "monte_carlo"
OLD = rv.HERE
core = rv.core
SIM = rv.SIM
STAMP = HERE / "simulation_record.json"


def relative(p):
    return p.relative_to(REPO).as_posix()


def hashes(paths):
    return {relative(p): core.digest(p) for p in sorted(set(paths))}


def warm_inputs():
    """Follow the root manifest to the historical and calibration manifests."""
    manifest = BASE / "run_record.json"
    head = core.read(manifest)
    digest = head.pop("payload_sha256")
    core.require(
        sha256(
            json.dumps(head, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        == digest,
        "Warm-up manifest",
    )
    expected = head["inputs"] | head["outputs"]
    verified = hashes([manifest])

    def check(path):
        name = relative(path)
        actual = core.digest(path)
        core.require(expected[name] == actual, name)
        verified[name] = actual

    for name in list(expected):
        if (REPO / name).is_relative_to(BASE):
            check(REPO / name)
    cal = core.read(BASE / "calibration_run.json")
    core.require(
        cal["result_sha256"] == verified[relative(BASE / "fits.json")], "Calibration digest"
    )
    expected.update(cal["inputs"])
    for p in (
        BASE / "historical_run.json",
        rv.design.HERE / "quotes.csv",
        rv.design.HERE / "design.json",
        Path(rv.design.__file__),
        Path(core.__file__),
    ):
        check(p)
    history = core.read(BASE / "historical_run.json")
    core.require(history["warmup"] == 21 and len(history["outputs"]) == 266, "History coverage")
    expected.update(history["outputs"])
    for path in history["outputs"]:
        check(REPO / path)
    comp = core.read(BASE / "comparisons.json")
    table = "tables/filter_estimates.tex"
    expected[relative(BASE / table)] = comp["outputs"][table]
    check(BASE / table)
    return verified


def inputs():
    src = REPO / "src/stochvolmodels"
    files = [Path(m.__file__) for m in (rv, refine, results, rv.mc, rv.grid, rv.study)]
    files += [
        Path(__file__),
        OLD / "monte_carlo/results.json",
        src / "pricers/one_factor_sv.py",
        src / "pricers/_one_factor_mc.py",
        src / "models/one_factor.py",
        src / "data/option_chain.py",
    ]
    files += list((src / "models").glob("*/params.py")) + list(
        (src / "models").glob("*/kernels.py")
    )
    return warm_inputs() | hashes(files)


def job(key, r):
    """Patch locations in the worker, since Windows starts a new process."""
    with patch.multiple(rv, HERE=HERE, BASE=BASE):
        return rv.run_one(key, r, False)


def fine(key, r, seed):
    with patch.multiple(refine, HERE=HERE, BASE=BASE, OUT=OUT):
        return refine.repeat(key, seed, r)


def utc():
    return datetime.now(timezone.utc).isoformat()


class Locals(Enum):
    MC = "mc"
    VERIFY = "verify"


def run_local(local=Locals.MC, workers=10):
    start = perf_counter()
    begin = utc()
    signed = inputs()
    if local == Locals.VERIFY:
        record = core.read(STAMP)
        core.require(signed == record["inputs"], "MC input changed")
        for file, sha in record["outputs"].items():
            core.require(core.digest(REPO / file) == sha, file)
        return record
    data = core.read(BASE / "fits.json")
    fits = data["fits"]
    core.require(
        (len(fits), len(data["unrestricted"]), len(data["sensitivity"])) == (266, 38, 19), "Roster"
    )
    core.require(
        all(
            r["status"] == "validated"
            and not r["reused"]
            and (r["model"] != "Heston" or r["impose_feller"])
            for r in fits.values()
        ),
        "Fit selection",
    )
    core.require(
        asdict(SIM)
        == core.read(OLD / "monte_carlo/results.json")["simulation"]
        == dict(paths=65536, steps_per_year=360, refinement=3, seed=20261218),
        "MC policy",
    )
    core.require(set(rv.study.environment()["threads"].values()) == {"1"}, "Numerical thread count")
    (HERE / "validation").mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    state = HERE / "simulation_inputs.json"
    if state.exists():
        core.require(core.read(state) == signed, "MC input or script changed")
    else:
        rv.design.write_json(state, signed)
    print("Verified warm-up inputs. Running conditional MC.", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(job, key, r): key for key, r in fits.items()}
        for i, t in enumerate(as_completed(jobs), 1):
            core.require(t.result() == jobs[t], "Wrong fit")
            if i % 20 == 0 or i == 266:
                print(i, "of 266", round(perf_counter() - start, 2), "seconds", flush=True)
        with patch.multiple(results, HERE=HERE, BASE=BASE, TABLES=HERE / "tables", OUT=OUT):
            results.run_local(results.Locals.SIMULATE)
        split = perf_counter()
        flagged = [
            k
            for k in fits
            if core.read(HERE / "validation" / (k.replace("/", "_") + ".json"))["row"][
                "outside_3se"
            ]
        ]
        rows = []
        for seed in (SIM.seed, SIM.seed + 1):
            tasks = [pool.submit(fine, k, fits[k], seed) for k in flagged]
            for t in as_completed(tasks):
                rows.append(t.result())
                print(rows[-1], flush=True)
        pd.DataFrame(
            rows, columns=["key", "seed", "contracts", "outside", "max_abs_z"]
        ).sort_values(["key", "seed"]).to_csv(OUT / "reruns.csv", index=False)
    core.require(signed == inputs(), "Inputs changed during simulation")
    outputs = [state, HERE / "tables/mc_rows.tex", *(HERE / "validation").glob("*"), *OUT.glob("*")]
    record = dict(
        started_utc=begin,
        completed_utc=utc(),
        workers=workers,
        simulation=asdict(SIM),
        flagged=flagged,
        seconds=dict(
            main=split - start, refinement=perf_counter() - split, total=perf_counter() - start
        ),
        inputs=signed,
        outputs=hashes(outputs),
    )
    rv.design.write_json(STAMP, record)
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--workers", default=10, type=int)
    args = cli.parse_args()
    run_local(Locals.VERIFY if args.verify else Locals.MC, args.workers)
