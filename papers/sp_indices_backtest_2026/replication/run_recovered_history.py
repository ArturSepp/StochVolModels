"""Reprice missing funded positions outside the two previously verified stress windows."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from audit_stress_marks import HERE, jobs, solve

STRESS = HERE / "diagnostics/stress_marks"
OUTPUT = HERE / "recovered_history"
STRESS_FILES = {
    "levels": "303690d2668d30545b736f2ac93adceb9b901cb71beff626107c43d79f10951d",
    "marks": "fc8b505008c6b5664364f61cf36bf018d7471167efb68d05bb34de1da63f1811",
    "fits": "97176ab17628c11e067e0c0cb109f2a18bfd004750c9ec732e2693b34cc3c38a",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(cache, output, workers):
    source = HERE / "svm_results/run_manifest.json"
    acc = HERE / "accumulator_results/run_manifest.json"
    for name in ("daily", "issues", "allocations", "marks", "indices"):
        filename = name + ".csv"
        if digest(acc.parent / filename) != json.loads(acc.read_text())["outputs"][filename]:
            raise ValueError(f"Changed accumulator archive: {filename}")
    originals = [
        source.parent / f
        for f in ("daily_indices.csv", "issuance_coupons.csv", "daily_attribution.csv")
    ]
    identity = sha256(
        "".join(
            digest(p) for p in [HERE / "audit_stress_marks.py", source, acc, *originals]
        ).encode()
    ).hexdigest()
    checkpoints = output / ".checkpoints" / identity
    checkpoints.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name, expected in STRESS_FILES.items():
        path = STRESS / f"daily_three_anchors_{name}.csv"
        if digest(path) != expected:
            raise ValueError(f"Prior stress archive changed: {path}")
        tables[name] = pd.read_csv(path)
    brc = pd.read_csv(originals[0]).set_index("day").filter(regex="_nav$")
    accrual = pd.read_csv(acc.parent / "indices.csv").set_index("date").filter(regex="_nav$")
    if not brc.index.equals(accrual.index):
        raise ValueError("Different source calendars")
    published = pd.concat([brc, accrual], axis=1)
    required = set(published.index[published.isna().any(axis=1)]) - set(tables["levels"].date)
    pending_days = sorted(d for d in required if not (checkpoints / (d + ".json")).is_file())
    print(
        f"{len(published)} joint closes, {len(required)} additional dates with gaps, "
        f"{len(pending_days)} pending",
        flush=True,
    )
    errors = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = iter(jobs(cache, "daily", "three_anchors", requested_dates=pending_days))
        pending = {}
        count = 0
        while True:
            while len(pending) < workers * 3:
                task = next(tasks, None)
                if task is None:
                    break
                pending[pool.submit(solve, task)] = str(task[0].date())
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                day = pending.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    errors[day] = str(exc)
                    print(f"{day}: {exc}", flush=True)
                    continue
                with NamedTemporaryFile(mode="w", dir=checkpoints, delete=False) as stream:
                    json.dump(result, stream)
                Path(stream.name).replace(checkpoints / (day + ".json"))
                count += 1
                if count % 25 == 0:
                    print(f"{count}/{len(pending_days)} completed, latest {day}", flush=True)
    if errors:
        raise ValueError(f"Unresolved dates: {errors}")
    new = {k: [] for k in tables}
    for day in sorted(required):
        saved, nav, base, legs, fits = json.loads((checkpoints / (day + ".json")).read_text())
        if day != saved:
            raise ValueError(f"Mismatched checkpoint for {day}")
        new["levels"].extend(
            dict(date=day, series=k, nav=v, published_nav=base[k]) for k, v in nav.items()
        )
        new["marks"].extend(dict(date=day, **row) for row in legs)
        new["fits"].extend(dict(date=day, **row) for row in fits)
    for name, prior in tables.items():
        frame = pd.concat([prior, pd.DataFrame(new[name])], ignore_index=True)
        frame.sort_values("date", kind="stable").to_csv(
            output / f"recovery_{name}.csv", index=False
        )
    print(f"Verified rolling recovery for {len(required)} additional dates.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be at least 1")
    run(args.cache, args.output, args.workers)
