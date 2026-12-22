"""Full-panel option refits, preserving the four-example calibration and grid policy."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from enum import Enum, auto
from pathlib import Path
from time import perf_counter

import numpy as np

from ..calibration_panel_20261217 import design, select, study
from ..one_factor_sv import study as core
from . import history as hist
from .history import BASE, HERE, MODELS, ROOT, examples

OUT = HERE / "fits.json"
SECTIONS = ("fits", "sensitivity")
SESSION = HERE / "calibration_run.json"


def inputs():
    """Pin the baseline, archived starts, new historical records and example calibrations."""
    cases = hist.roster()
    log = core.read(hist.MANIFEST)
    core.require(log["inputs"] == hist.fingerprints(cases) and log["count"] == 266, "Histories")
    _, source = examples.inputs()
    for f in (Path(__file__), Path(hist.__file__), hist.MANIFEST, examples.OUT,
              examples.HERE / "run_record.json"):
        source[f.relative_to(ROOT).as_posix()] = core.digest(f)
    saved = core.read(examples.HERE / "run_record.json")
    core.require(saved["outputs_sha256_relative_to_here"]["fits.json"] == core.digest(examples.OUT),
                 "Changed example fits")
    old = core.read(BASE)["fits"]
    jobs = {}
    for label, case in cases.items():
        for model in MODELS:
            key = label+"/"+model
            path = hist.output(case, model)
            sha = core.digest(path)
            rel = path.relative_to(hist.hf.REPO).as_posix()
            core.require(log["outputs"][rel] == sha, rel)
            h = core.read(path)
            ref = old[key]
            core.require(h["market"] == label and h["model"] == model and
                         h["end"] < h["date"] == ref["date"] == case["date"], key)
            core.require(ref["status"] == "validated" and ref["quotes"] == sum(case["counts"]), key)
            np.testing.assert_allclose(ref["physical"]["kappa"], h["shared_speed"],
                                       rtol=0, atol=1e-12)
            if model == "Quadratic":
                core.require(h["K1"]["passed"], key)
                for field in ("kappa1", "kappa2", "theta", "beta", "epsilon"):
                    core.require(h["parameters"][field] == ref["physical"][field], key)
            jobs["fits", key] = (key, ref, h, sha)
            if model == "GARCH" and h["moment_usage"] >= study.CAP-1e-7:
                jobs["sensitivity", key] = (key, ref, h["without_moment_cap"], sha)
    core.require(set(old) == {k for s, k in jobs if s == "fits"}, "Roster")
    return jobs, source


def checkpoint(section, r):
    return HERE / "checkpoints" / section / r["asset"] / r["date"] / (r["model"]+".json")


def confirm(row, job):
    """Check the actually priced speed and all four free coordinates before acceptance."""
    key, old, h, _ = job
    m = row["model"]
    core.require(row["market"]+"/"+m == key and row["date"] == h["date"], key)
    core.require(row["history_parameters"] == h["parameters"] and
                 row["own_speed"] == h["speed"], key)
    core.require(row["bounds"] == old["bounds"] and row["quotes"] == old["quotes"], key)
    if row["status"] != "validated":
        raise ValueError((key, row["attempts"][-1].get("error"), row.get("max_gap_pp")))
    core.require(row["shape"] and row["max_gap_pp"] < design.TOL and not row["reused"], key)
    p = row["parameters"]
    if m == "Quadratic":
        core.require(all(p[f] == h["parameters"][f] for f in ("kappa1", "kappa2")), key)
    else:
        param = {"Linear": "kappa1", "ThreeHalves": "a"}.get(m, "kappa")
        core.require(p[param] == h["speed"], key)
    validated = study.restrictions(row, np.asarray(row["x"]))
    core.require(validated["parameters"] == p, key)


def save_result(section, job, row, source):
    key, _, _, sha = job
    row = dict(row, panel_source=source, panel_history_sha256=sha)
    dest = checkpoint(section, row)
    dest.parent.mkdir(parents=True, exist_ok=True)
    design.write_json(dest, row)
    confirm(row, job)
    print(section, key, row["status"], round(row["rmse_pp"], 6),
          round(row["wall_s"], 1), "s", flush=True)


def collect(jobs, meta):
    data = dict(fits={}, sensitivity={}, sessions=meta["sessions"], environment=meta["environment"],
                inputs=meta["inputs"], solver=core.SOLVER, tolerance_pp=design.TOL,
                margin=design.MARGIN)
    for (section, key), job in jobs.items():
        row = core.read(checkpoint(section, job[1]))
        confirm(row, job)
        core.require(row["panel_history_sha256"] == job[3], key)
        data[section][key] = row
    for s in SECTIONS:
        select.annotate(dict(fits=data[s], reference={}))
    design.write_json(OUT, data)


class Locals(Enum):
    FIT = auto()


def run_local(local=Locals.FIT, workers=16, retry=False):
    if local != Locals.FIT:
        raise ValueError(local)
    env = study.environment()
    core.require(set(env["threads"].values()) == {"1"}, "Set thread counts to one")
    jobs, hashes = inputs()
    meta = dict(inputs=hashes, environment=env, sessions=[])
    if SESSION.exists():
        meta = core.read(SESSION)
        core.require(meta["inputs"] == hashes and meta["environment"] == env, "Changed job inputs")
    controls = core.read(examples.OUT)
    pending = []
    for (section, key), job in jobs.items():
        dest = checkpoint(section, job[1])
        if dest.is_file():
            row = core.read(dest)
            if row["status"] == "validated" or not retry:
                confirm(row, job)
                continue
        if key in controls[section]:
            save_result(section, job, controls[section][key], "four-example calibration")
        else:
            pending.append((section, key))
    pending.sort(key=lambda j: -jobs[j][1]["optimizer_s"])
    if pending:
        start = perf_counter()
        session = dict(workers=workers, submitted=len(pending), completed=0, errors={})
        meta["sessions"].append(session)
        design.write_json(SESSION, meta)
        print(len(pending), "new jobs on", workers, "workers", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(examples.run_one, *jobs[j]): j for j in pending}
            for task in as_completed(futures):
                section, key = futures[task]
                try:
                    row = task.result()
                    save_result(section, jobs[section, key], row, "panel refit")
                    session["completed"] += 1
                except Exception as exc:
                    session["errors"][section+"/"+key] = repr(exc)
                    print("FAILED", section, key, repr(exc), flush=True)
                session.update(seconds=perf_counter()-start)
                design.write_json(SESSION, meta)
        core.require(not session["errors"], session["errors"])
    collect(jobs, meta)
    print("Verified", len(jobs), "option fits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--retry", action="store_true")
    run_local(**vars(parser.parse_args()))
