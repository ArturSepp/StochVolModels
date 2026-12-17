"""Run one reproducible offline stage in a new output directory."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import scipy
import stochvolmodels

from .calibration import evaluate
from .study import KEYS, LOCAL, SENSITIVITY, digest, read, require, save


def latest(root, stage):
    choices = sorted(p for p in root.glob(f"*Z-{stage}") if (p / "complete.json").is_file())
    if not choices:
        raise FileNotFoundError(f"Run --stage {stage} first under {root}")
    return choices[-1]


def check_source(path, hashes, stages):
    """Reject stale or incompatible inputs before mixing outputs from separate runs."""
    meta = read(path / "complete.json")
    require(meta["stage"] in stages, f"Expected {stages} in {path}")
    require(all(meta["inputs"][k] == v for k, v in hashes.items()),
            f"Quote or design mismatch in {path}")


def calculate(folder, jobs, workers, out):
    results = {}
    failures = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(evaluate, folder, job): key for key, job in jobs.items()}
        for task in as_completed(tasks):
            key = tasks[task]
            try:
                record = task.result()
            except Exception as exc:
                failures[key] = repr(exc)
                print(key, repr(exc), file=sys.stderr, flush=True)
                continue
            results[key] = record
            save(out / f"case_{list(jobs).index(key):03}.json", dict(key=key, result=record))
            print(len(results), "/", len(jobs), key, record["rmse_pp"], flush=True)
    if failures:
        save(out / "failures.json", failures)
        raise RuntimeError(f"Failed cases in {out}: {list(failures)}")
    save(out / "fits.json", {key: results[key] for key in jobs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=(
        "replay", "fit", "report", "relative", "bounds", "loadings", "sensitivity",
    ))
    parser.add_argument("--inputs", type=Path, default=LOCAL / "inputs")
    parser.add_argument("--output", type=Path, default=LOCAL / "runs")
    parser.add_argument("--fit-dir", type=Path)
    parser.add_argument("--replay-dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--start", choices=("warm", "market"), default="warm")
    args = parser.parse_args()
    stage, folder = args.stage, args.inputs.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.output.resolve() / f"{stamp}-{stage}"
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    begin = perf_counter()
    names = ["quotes.csv", "design.json"]
    if stage == "replay":
        names.append("archive.json")
    if stage in ("fit", "sensitivity") and args.start == "warm":
        names.append("warm.json")
    hashes = {k: digest(folder / k) for k in names}
    if (folder / "inputs.json").exists():
        inputs = read(folder / "inputs.json")["files"]
        require(all(inputs[k] == v for k, v in hashes.items()), "Offline input hash mismatch")
    data = dict(stage=stage, inputs=hashes, python=sys.version, numpy=np.__version__,
                scipy=scipy.__version__, package=stochvolmodels.__version__, workers=args.workers)
    if stage in ("replay", "fit", "sensitivity"):
        design = read(folder / "design.json")
        keys = [SENSITIVITY] if stage == "sensitivity" else KEYS
        jobs = {k: dict(design=design[k]) for k in keys}
        if stage == "replay":
            archive = read(folder / "archive.json")
            for k in keys:
                jobs[k]["archive"] = archive[k]
        elif args.start == "warm":
            warm = read(folder / "warm.json")
            for k in keys:
                jobs[k]["start"] = warm[k]
        data["start"] = "fixed" if stage == "replay" else args.start
        calculate(folder, jobs, args.workers, out)
    else:
        from .report import experiments, report, summarize_experiment

        fits = args.fit_dir or latest(args.output, "fit")
        data["fit_dir"] = fits.name
        if stage == "report":
            check_source(fits, hashes, ("fit",))
            replay = args.replay_dir or latest(args.output, "replay")
            check_source(replay, hashes, ("replay",))
            data["replay_dir"] = replay.name
            report(folder, replay, fits, out)
        else:
            check_source(fits, hashes, ("fit", "replay"))
            original = read(fits / "fits.json")
            jobs = experiments(stage, original, out)
            calculate(folder, jobs, args.workers, out)
            summarize_experiment(stage, original, read(out / "fits.json"), out, folder)
    data["seconds"] = perf_counter()-begin
    save(out / "complete.json", data)
    print("Completed", stage, data["seconds"], flush=True)


if __name__ == "__main__":
    main()
