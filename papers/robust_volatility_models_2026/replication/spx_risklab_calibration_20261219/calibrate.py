"""Refit the nine frozen SPX surfaces with the Risk Lab historical vectors.

Run as a module from the repository root. Each worker uses the original panel
calibrator with a process-local case override. The old panel is read only.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from enum import Enum, auto
from pathlib import Path
from time import perf_counter

import numpy as np

from ..calibration_panel_20261217 import design, select, study
from ..one_factor_sv import study as core
from ..spx_risklab_history_20261219.history import SPY_SHA

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HISTORY = ROOT / "spx_risklab_history_20261219"
OUT = HERE / "fits.json"
OLD = study.OUT
PANEL_SHA = "8e20c946bc00217ecb97a9b5156e4e2f5dfb3ae04214ffd8b599d2237d9a8670"


def inputs() -> tuple[dict, dict, dict]:
    """Verify both frozen input bundles and derive the nine dated cases."""
    manifest = HISTORY / "run_record.json"
    core.require(core.digest(OLD) == PANEL_SHA, "Panel changed")
    old, meta = core.read(OLD), core.read(manifest)
    files = [Path(__file__), OLD, manifest, design.OLD, Path(core.__file__),
             Path(study.independent.__file__), Path(select.__file__)]
    for name, digest in old["fingerprint"].items():
        path = design.HERE / name
        core.require(core.digest(path) == digest, name)
        files.append(path)
    spy = HISTORY / "inputs/spy_risklab.txt"
    files.append(spy)
    # The run record includes machine-specific paths and timings. Pin the data instead.
    recorded = meta["inputs"][spy.relative_to(ROOT).as_posix()]
    core.require(recorded == core.digest(spy) == SPY_SHA, "Changed Risk Lab SPY data")
    new = {}
    for label, case in study.cases().items():
        if case["asset"] != "SPX":
            continue
        date = case["date"]
        path = HISTORY / "spx" / date / "history.json"
        files.append(path)
        digest = core.digest(path)
        core.require(meta["outputs"][path.relative_to(ROOT).as_posix()] == digest, date)
        h = core.read(path)
        core.require(h["case"] == "spx" and h["end"] < h["date"] == date, label)
        core.require(h["hashes"][spy.name] == SPY_SHA, label)
        core.require(len(h["runs"]) == 2 and all(v["success"] for v in h["runs"]), date)
        physical = {k: h["parameters"][k] for k in ("theta", "kappa1", "kappa2", "beta", "epsilon")}
        physical["kappa"] = physical["kappa1"] + physical["kappa2"] * physical["theta"]
        source = {**case["source"], "history": digest, "history_end": h["end"],
                  "rv": h["hashes"][spy.name], "rv_n": h["rv_n"]}
        core.require(source["archive"] == core.digest(design.OLD), label)
        new[label] = {**case, "physical": physical, "source": source}
    core.require(len(new) == 9 and len({v["date"] for v in new.values()}) == 9, "SPX dates")
    core.require(all(not v["excluded"] for v in new.values()), "Screen")
    core.require(old["solver"] | {"max_nfev": old["max_nfev"]} == core.SOLVER, "Solver")
    core.require(old["main_margin"] == design.MARGIN and old["delta_min"] == .05, "Policy")
    hashes = {path.relative_to(ROOT).as_posix(): core.digest(path) for path in files}
    return new, old, hashes


def verify_completed(records: dict, cases: dict, hashes: dict) -> None:
    """Check all numerical inputs when reading a finished panel across driver revisions."""
    saved = records["fingerprint"]
    core.require(records["design"] == cases and saved.keys() == hashes.keys(), "Changed inputs")
    # A completed fit can be analysed after a driver edit or a new timing log.
    # Resuming optimisation below still requires the entire original fingerprint.
    provenance = {Path(__file__).resolve(), HISTORY / "run_record.json"}
    for name, digest in hashes.items():
        if ROOT / name not in provenance:
            core.require(saved[name] == digest, name)
    expected = {f"{label}/{model}" for label in cases for model in core.MODELS}
    core.require(set(records["fits"]) == expected, "Incomplete SPX panel")


def run_one(key: str, case: dict, prior: dict) -> dict:
    """Reprice the old vector, then reoptimise both panel starts under the new speeds."""
    label, model = key.split("/")
    cases = study.cases()
    original = cases[label]
    s = core.surface(design.HERE, label)
    core.require(prior["status"] == "validated" and prior["physical"] == original["physical"], key)
    core.require([len(x) for x in s.indices] == case["counts"], key)
    p = core.parameters(model, prior["physical"], prior["x"])
    iv, _ = design.price(s, p, prior["grids"][-1], 56)
    score = design.score(s, iv)
    gaps = {name: float(abs(score[name] - prior[name])) for name in core.METRICS}
    gaps["max_iv_pp"] = float(100 * np.max(abs(iv - prior["iv"])))
    core.require(max(gaps.values()) < 1e-8, f"Old price replay {key} failed: {gaps}")
    # The panel caches its design per process. Restore it even if pricing raises.
    try:
        cases[label] = case
        result = study.calibrate(key, free=False)
    finally:
        cases[label] = original
    core.require(result["physical"] == case["physical"] and not result["reused"], key)
    core.require(result["quotes"] == prior["quotes"], key)
    result["replay_difference"] = gaps
    return result


class Locals(Enum):
    FIT = auto()


def run_local(local: Locals = Locals.FIT, workers: int = 10) -> None:
    """Schedule longer calibrations first and checkpoint each completed fit."""
    if local != Locals.FIT:
        raise ValueError(local)
    env = study.environment()
    core.require(set(env["threads"].values()) == {"1"}, "Set library thread counts to one")
    cases, old, hashes = inputs()
    jobs = [label + "/" + m for label in cases for m in core.MODELS]
    jobs.sort(key=lambda k: old["fits"][k].get("wall_s", old["fits"][k]["optimizer_s"]),
              reverse=True)
    data = dict(environment=env, fingerprint=hashes, design=cases, fits={}, reference={},
                main_margin=design.MARGIN, delta_min=.05, weighting=old["weighting"],
                solver=core.SOLVER, sessions=[])
    if OUT.exists():
        saved = core.read(OUT)
        for field in ("environment", "fingerprint", "design", "solver"):
            core.require(saved[field] == data[field], "Changed " + field)
        data = saved
    pending = [key for key in jobs if key not in data["fits"]]
    print(len(pending), "new fits on", workers, "workers", flush=True)
    if pending:
        begin = perf_counter()
        session = dict(workers=workers, completed=0)
        data["sessions"].append(session)
        design.write_json(OUT, data)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = {pool.submit(run_one, k, cases[k.split("/")[0]], old["fits"][k]): k
                     for k in pending}
            for task in as_completed(tasks):
                key = tasks[task]
                r = task.result()
                data["fits"][key] = r
                session.update(completed=session["completed"] + 1, wall_s=perf_counter() - begin)
                design.write_json(OUT, data)
                print(len(data["fits"]), key, r["status"], r.get("rmse_pp"),
                      round(r["wall_s"], 1), "s", flush=True)
    core.require(set(data["fits"]) == set(jobs) and len(jobs) == 63, "Incomplete")
    select.annotate(data)
    design.write_json(OUT, data)
    study.metrics(data["fits"]).to_csv(HERE / "surface_metrics.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=10)
    run_local(workers=cli.parse_args().workers)
