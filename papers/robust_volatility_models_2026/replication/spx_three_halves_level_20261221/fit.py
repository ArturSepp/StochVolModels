"""Controlled rerun of 3/2 historical levels and SPX smiles with the 21-session warm-up."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from enum import Enum
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ..warmup_21_20261221 import history as h, calibrate as cal

HERE = Path(__file__).resolve().parent
BASE = h.HERE
REPO = h.hf.REPO
hf = h.hf
core = h.core
read = core.read
write = h.design.write_json
check = core.require
NAME = "ThreeHalves"
DESIGN = hf.design
CAP = 2.50


def coordinate(r):
    return np.array(r["runs"][r["selected_start"] - 1]["x"])


def cases():
    return {k: c for k, c in h.old.roster().items() if c["asset"] == "SPX"}


def folder(cap):
    return HERE / ("level_%04d" % round(cap * 100))


def output(cap, case):
    return folder(cap) / "histories" / case["date"] / "history.json"


def input_set():
    jobs, hashes = cal.roster()
    original = read(BASE / "fits.json")["fits"]
    check(core.digest(BASE / "fits.json") == read(cal.LOG)["result_sha256"], "Production fit hash")
    hist = read(h.RECORD)["inputs"]
    data = h.old.fingerprints(cases())
    for k, sha in data.items():
        check(hist[k] == sha, k)
    files = hf.digests(
        [Path(__file__), BASE / "fits.json", cal.LOG, h.RECORD, Path(cal.study.__file__)]
    )
    items = {}
    for label, c in cases().items():
        key = label + "/" + NAME
        base, old, sha = jobs["fits", key]
        check(
            abs(coordinate(old)[0] - 0.75) < 1e-12
            and old["bounds"][0] == [0.035, 0.75]
            and original[key]["own_speed"] == old["speed"],
            key,
        )
        files.update(hf.digests([h.dest(c, NAME)]))
        items[key] = (base, old, sha)
    check(len(items) == 9, "SPX roster")
    return items, hashes | data | files


def one(cap, label, c, data, old):
    path = output(cap, c)
    if not path.exists():
        r = h.estimate("spx", hf.THREE, data)
        r.update(market=label, baseline_sha256=core.digest(h.dest(c, NAME)))
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, r)
    r = read(path)
    check(
        r["bounds"] == [[0.035, cap]] + old["bounds"][1:]
        and r["baseline_sha256"] == core.digest(h.dest(c, NAME)),
        label,
    )
    for name in [
        "date",
        "n",
        "n_scored",
        "score_start",
        "hashes",
        "warmup",
        "mean_return",
        "start",
        "end",
        "scale",
        "median_index",
        "optimizer_fields",
    ]:
        check(r[name] == old[name], name)
    check(
        [s["start"] for s in old["runs"]] == [s["start"] for s in r["runs"]]
        and all(s["success"] for s in r["runs"]),
        label,
    )
    p = r["parameters"]
    np.testing.assert_allclose(
        r["stationary_rms_vol"] ** 2, p["a"] / (p["c"] + 0.5 * p["nu"] ** 2), rtol=1e-12
    )
    check(r["mean_score"] >= old["mean_score"] - 1e-9, "Lower score for " + label)
    x = coordinate(r)
    print(
        label,
        "level %.6f, a %.6f, c %.6f, RMS %.6f, gain %.5f"
        % (
            x[0],
            x[1],
            p["c"],
            r["stationary_rms_vol"],
            (r["mean_score"] - old["mean_score"]) * r["n_scored"],
        ),
        flush=True,
    )
    return r, core.digest(path)


def smile(cap, key, baseline, hist, sha):
    with patch.object(cal, "HERE", folder(cap)):
        p = cal.checkpoint("fits", key)
        if not p.exists():
            cal.fit("fits", key, baseline, hist, sha)
        out = read(p)
        cal.confirm(out, "fits", key, baseline, hist, sha)
        return out


class Locals(Enum):
    ALL = "all"
    HISTORY = "history"


def run_local(local=Locals.ALL, cap=CAP, workers=9):
    start = perf_counter()
    check(cap >= 0.75 and cap == round(cap, 2), "Invalid cap")
    env = cal.study.environment()
    check(set(env["threads"].values()) == {"1"}, "Check BLAS threads")
    jobs, hashes = input_set()
    samples = h.old.samples(cases())
    out = folder(cap)
    out.mkdir(exist_ok=True)
    if (out / "inputs.json").exists():
        check(read(out / "inputs.json") == hashes, "Source changed")
    else:
        write(out / "inputs.json", hashes)

    def higher(asset, model, level):
        starts, box, scale, names = DESIGN(asset, model, level)
        check(
            asset == "spx" and model == hf.THREE and tuple(box[0]) == (0.035, 0.75),
            "Wrong coordinate",
        )
        box[0] = (0.035, cap)
        return starts, box, scale, names

    fits = {}
    with patch.object(hf, "design", higher), ThreadPoolExecutor(workers) as pool:
        todo = {
            pool.submit(one, cap, label, c, samples[label], jobs[label + "/" + NAME][1]): label
            + "/"
            + NAME
            for label, c in cases().items()
        }
        for future in as_completed(todo):
            fits[todo[future]] = future.result()
    split = perf_counter()
    if local == Locals.HISTORY:
        return
    (out / "checkpoints/fits").mkdir(parents=True, exist_ok=True)
    print("Starting option calibrations", round(split - start, 1), "s", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        todo = {
            pool.submit(smile, cap, k, jobs[k][0], *fits[k]): k
            for k in sorted(fits, key=lambda s: -jobs[s][0]["optimizer_s"])
        }
        options = {}
        errors = {}
        for future in as_completed(todo):
            k = todo[future]
            try:
                r = future.result()
                options[k] = r
                print(
                    k,
                    "RMSE",
                    round(r["rmse_pp"], 6),
                    "elapsed",
                    round(perf_counter() - split, 1),
                    flush=True,
                )
            except Exception as e:
                errors[k] = repr(e)
                print("FAILED", k, str(e)[:500], flush=True)
    check(not errors, errors)
    check(input_set()[1] == hashes, "Inputs changed")
    write(out / "fits.json", {"fits": {k: options[k] for k in jobs}})
    write(
        out / "record.json",
        dict(
            cap=cap,
            environment=env,
            seconds=dict(historical=split - start, options=perf_counter() - split),
            inputs=hashes,
            outputs=hf.digests(
                [path for path in out.rglob("*.json") if path.name != "record.json"]
            ),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cap", type=float, default=CAP)
    cli.add_argument("--history", action="store_true")
    args = cli.parse_args()
    run_local(Locals.HISTORY if args.history else Locals.ALL, args.cap)
