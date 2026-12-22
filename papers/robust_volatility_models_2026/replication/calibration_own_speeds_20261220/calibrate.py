"""Calibrate the four example surfaces with model-specific historical speeds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from enum import Enum, auto
from pathlib import Path
from time import perf_counter

import numpy as np

from ..calibration_grid_report_20261219 import reprice
from ..calibration_panel_20261217 import design, select, study
from ..one_factor_sv import study as core

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HISTORY = ROOT / "historical_filter_all_models_20261220"
BASE = ROOT / "spx_risklab_exhibits_20261219/fits.json"
OUT = HERE / "fits.json"
EXAMPLES = dict(zip(select.EXAMPLES, ("spx", "gld", "tlt_positive", "btc"), strict=True))
MODELS = reprice.MODELS
NAMES = reprice.NAMES
SECTIONS = ("fits", "sensitivity")


def inputs():
    """Match 28 frozen histories to the exact published four-surface comparison."""
    old = core.read(BASE)
    record = core.read(HISTORY / "run_record.json")
    files = [Path(__file__), BASE, HISTORY / "run_record.json", HISTORY / "filter_models.py",
             design.OLD, Path(core.__file__), Path(study.independent.__file__),
             Path(select.__file__), Path(reprice.__file__)]
    for name, sha in old["fingerprint"].items():
        f = design.HERE / name
        core.require(core.digest(f) == sha, name)
        files.append(f)
    core.require(old["main_margin"] == design.MARGIN and old["delta_min"] == .05, "Policy")
    core.require(old["solver"] | {"max_nfev": old["max_nfev"]} == core.SOLVER, "Solver")
    jobs = {}
    for label, asset in EXAMPLES.items():
        case = study.cases()[label]
        core.require(case["source"]["archive"] == core.digest(design.OLD), label)
        for model in MODELS:
            key = label + "/" + model
            prior = old["fits"][key]
            date = prior["date"]
            path = HISTORY / asset / date / model / "history.json"
            files.append(path)
            sha = core.digest(path)
            core.require(sha == record["outputs"][path.relative_to(HERE.parents[3]).as_posix()],
                         key)
            h = core.read(path)
            core.require(h["model"] == model and h["case"] == asset and
                         h["end"] < h["date"] == date == case["date"], key)
            core.require(prior["status"] == "validated" and
                         prior["physical"]["kappa"] == h["shared_speed"], key)
            if model == "Quadratic":
                core.require(h["K1"]["passed"] and h["speed"] == h["shared_speed"], key)
                for field in ("kappa1", "kappa2", "theta", "beta", "epsilon"):
                    np.testing.assert_allclose(prior["physical"][field], h["parameters"][field],
                                               rtol=1e-12, atol=1e-14)
            for section in SECTIONS:
                if section == "sensitivity":
                    if model != "GARCH" or h["moment_usage"] < study.CAP-1e-7:
                        continue
                    h = h["without_moment_cap"]
                core.require(len(h["runs"]) == 2 and all(v["success"] for v in h["runs"]), key)
                jobs[section, key] = (key, prior, h, sha)
    core.require(len(jobs) == 31, "Expected 28 pairs plus three GARCH sensitivity fits")
    hashes = {p.relative_to(ROOT).as_posix(): core.digest(p) for p in files}
    return jobs, hashes


def run_one(key, prior, history, sha):
    """Reprice the shared vector, then refit the original four option parameters."""
    label, model = key.split("/")
    cases = study.cases()
    original = cases[label]
    s = core.surface(design.HERE, label)
    core.require([len(g) for g in s.indices] == original["counts"], key)
    replay = reprice.reprice(prior)
    gaps = {c: float(abs(replay[c]-prior[c])) for c in core.METRICS}
    gaps["max_iv_pp"] = float(100*np.max(abs(replay["iv"]-np.array(prior["iv"]))))
    core.require(max(gaps.values()) < 1e-8, f"Shared-speed replay failed {key}: {gaps}")
    # The panel's 3/2 box depends on the old quadratic theta. Retain it so that
    # only the speed changes. The 3/2 pricer interprets the speed slot as a.
    physical = dict(prior["physical"], kappa=history["speed"])
    case = dict(original, physical=physical, source=dict(prior["source"], own_history=sha))
    try:
        cases[label] = case
        d = study.details(key)
        core.require(d["bounds"] == prior["bounds"], key + " search box changed")
        result = study.calibrate(key, free=False)
    finally:
        cases[label] = original
    core.require(not result["reused"] and result["quotes"] == prior["quotes"], key)
    result.update(shared_speed=prior["physical"]["kappa"], own_speed=history["speed"],
                  history_end=history["end"], history_parameters=history["parameters"],
                  replay_difference=gaps)
    # Keep only the parameters actually used by the option model in this field.
    if model != "Quadratic":
        result["physical"] = {"kappa": history["speed"]}
    if result["status"] == "validated":
        priced = reprice.reprice(result)
        result = reprice.report_record(result, priced)
        result.update(shape=priced["shape"], width_used=priced["width_used"])
        result["max_gap_pp"] = max(result["grid_gap_pp"], result["reference_gap_pp"])
        if result["max_gap_pp"] >= design.TOL or not priced["shape"]:
            result["status"] = "review"
    return result


class Locals(Enum):
    FIT = auto()


def run_local(local=Locals.FIT, workers=10, retry=False):
    """Run independent panel fits with one numerical library thread per worker."""
    if local != Locals.FIT:
        raise ValueError(local)
    env = study.environment()
    core.require(set(env["threads"].values()) == {"1"}, "Set thread counts to one")
    jobs, hashes = inputs()
    data = dict(environment=env, inputs=hashes, solver=core.SOLVER, margin=design.MARGIN,
                tolerance_pp=design.TOL, fits={}, sensitivity={}, sessions=[])
    if OUT.is_file():
        saved = core.read(OUT)
        for k in ("inputs", "solver", "environment", "margin", "tolerance_pp"):
            core.require(data[k] == saved[k], "Changed " + k)
        data = saved
    pending = [(section, k) for section, k in jobs if k not in data[section] or
               (retry and data[section][k]["status"] != "validated")]
    pending.sort(key=lambda job: -jobs[job][1]["optimizer_s"])
    if pending:
        t = perf_counter()
        session = dict(workers=workers, completed=0)
        data["sessions"].append(session)
        print(len(pending), "jobs on", workers, "workers", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = {pool.submit(run_one, *jobs[job]): job for job in pending}
            for task in as_completed(tasks):
                section, key = tasks[task]
                try:
                    r = task.result()
                except Exception as exc:
                    print(section, key, "FAILED", repr(exc), flush=True)
                    continue
                data[section][key] = r
                session.update(completed=session["completed"]+1, seconds=perf_counter()-t)
                design.write_json(OUT, data)
                print(session["completed"], section, key, r["status"], r.get("rmse_pp"),
                      round(r["wall_s"], 1), "s", flush=True)
    core.require(all(k in data[section] for section, k in jobs), "Incomplete run")
    for section in SECTIONS:
        select.annotate(dict(fits=data[section], reference={}))
    design.write_json(OUT, data)
    for section, key in jobs:
        r = data[section][key]
        core.require(r["status"] == "validated", (key, r["attempts"][-1].get("error")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--retry", action="store_true")
    run_local(**vars(parser.parse_args()))
