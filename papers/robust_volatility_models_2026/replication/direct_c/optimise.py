"""Independent fresh solves in native c. The published checkpoints are read only for comparisons."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from enum import Enum
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from .panel import ROOT, NAME, DELTA, fit, spx, core, read, write, check, hf, case_file, validate3

OUT = ROOT / "refits"


def solve_history(label, prior, sample):
    # Use the same log-variance projection with the original SPX clock or explicit calendar dt.
    calc = spx.estimate if prior["case"] == "spx" else fit.estimate
    r = calc(label, prior, sample, DELTA)
    check(r["warmup"] == 21 and r["margin"] == r["map_margin"] == DELTA, label)
    check(
        min(r["stationary"]["alpha"], r["index_stationary"]["alpha"]) >= 2 + DELTA - 1.0e-12, label
    )
    check(all(run["success"] for run in r["runs"]), label)
    return r


def solve_options(label, base, history, path, folder):
    """Use the original two starts, signed quotes, vega weights and analytical independent check."""

    def output(delta, key, stage):
        check(key == label and delta == DELTA and stage == "options", key)
        return folder / "options" / (key + ".json")

    with patch.object(spx, "location", output):
        row = spx.option(DELTA, label + "/" + NAME, base, history, core.digest(path))
    validate3(row)
    return row


class Locals(Enum):
    HISTORY = "history"
    BOTH = "both"


def run_local(local=Locals.BOTH, labels=None, workers=10):
    cases = fit.h.old.roster()
    if labels:
        cases = {s: cases[s] for s in labels}
    check(len(cases) > 0 and workers >= 1, "Empty selection or worker count")
    jobs, source = fit.cal.roster()
    inputs = source | hf.digests(
        [
            Path(__file__),
            Path(fit.__file__),
            Path(spx.__file__),
            Path(spx.profile.__file__),
            Path(__file__).with_name("panel.py"),
            *[fit.h.dest(c, NAME) for c in cases.values()],
        ]
    )
    samples = fit.h.old.samples(cases)
    folder = OUT / fit.utc().replace(":", "").replace("+", "_")
    (folder / "history").mkdir(parents=True)
    (folder / "options").mkdir()
    results = {}
    inputs.update(fit.h.old.fingerprints(cases))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {
            pool.submit(solve_history, k, jobs["fits", k + "/" + NAME][1], samples[k]): k
            for k in cases
        }
        for task in as_completed(tasks):
            label = tasks[task]
            result = task.result()
            write(folder / "history" / (label + ".json"), result)
            results[label] = result
    opts = {}
    if local == Locals.BOTH:
        with ProcessPoolExecutor(max_workers=min(workers, len(cases))) as pool:
            tasks = {
                pool.submit(
                    solve_options,
                    k,
                    jobs["fits", k + "/" + NAME][0],
                    results[k],
                    folder / "history" / (k + ".json"),
                    folder,
                ): k
                for k in cases
            }
            for task in as_completed(tasks):
                label = tasks[task]
                opts[label] = task.result()
                print(label, opts[label]["rmse_pp"], flush=True)
    rows = []
    for k in cases:
        h = results[k]
        out = dict(
            market=k,
            date=h["date"],
            score=h["mean_score"],
            a=h["speed"],
            c_P=h["parameters"]["c"],
            c_index=h["parameters"]["c_Q"],
            alpha_P=h["stationary"]["alpha"],
            alpha_index=h["index_stationary"]["alpha"],
        )
        if k in opts:
            q = opts[k]
            out.update(
                rmse_pp=q["rmse_pp"],
                c_option=q["parameters"]["c"],
                alpha_option=q["stationary"]["alpha"],
            )
        for stage in ("history", "options"):
            ref = case_file(k, stage)
            if ref.exists() and (stage == "history" or k in opts):
                inputs.update(hf.digests([ref]))
                original = read(ref)
                if stage == "history":
                    out["score_change"] = h["mean_score"] - original["mean_score"]
                    out["max_history_param_change"] = max(
                        abs(v - original["parameters"][p]) for p, v in h["parameters"].items()
                    )
                else:
                    out["rmse_change_pp"] = q["rmse_pp"] - original["rmse_pp"]
                    out["max_iv_change_pp"] = 100 * np.abs(np.array(q["iv"]) - original["iv"]).max()
        rows.append(out)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "comparison.csv", index=False)
    write(
        folder / "run_record.json",
        dict(
            margin=DELTA,
            inputs=inputs,
            outputs=hf.digests([folder / "comparison.csv", *folder.glob("*/*.json")]),
        ),
    )
    print(
        "Verified", len(rows), "histories and", len(opts), "option fits in", folder.name, flush=True
    )
    print(table.filter(like="change").abs().max().to_string())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=[s.value for s in Locals])
    cli.add_argument("--markets", nargs="+", help="Exact labels from the screen, default all 38")
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    run_local(Locals(args.stage), args.markets, args.workers)
