"""Rebuild the seven Heston comparators and conditional MC for all model-specific fits."""

from __future__ import annotations

from enum import Enum
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch


from papers.robust_volatility_models_2026.replication.calibration_grid_report_20261219 import (
    reprice as grid,
)
from papers.robust_volatility_models_2026.replication.calibration_panel_20261217 import (
    design,
    monte_carlo as mc,
    study,
)
from papers.robust_volatility_models_2026.replication.own_speed_panel_20261220 import (
    calibrate as panel,
)

HERE = Path(__file__).resolve().parent
BASE = panel.HERE
OLD = BASE.parent / "spx_risklab_exhibits_20261219"
SIM = mc.Simulation()
core = design.core


def free_fit(key, r):
    label = r["market"]
    d = dict(study.cases()[label], physical=dict(r["physical"]), source=r["source"])
    with patch.dict(study.cases(), {label: d}), patch.object(study, "FREE", key):
        raw = study.calibrate(key, free=True)
    assert raw["status"] == "validated" and not raw["impose_feller"]
    assert all(run["success"] for run in raw["attempts"][-1]["runs"])
    calc = grid.reprice(raw)
    free = grid.report_record(raw, calc)
    for field in ("date", "market", "physical", "bounds", "quotes", "model"):
        assert r[field] == free[field], (key, field)
    assert r["impose_feller"] and r["own_speed"] == free["parameters"]["kappa"]
    assert calc["shape"] and max(free["grid_gap_pp"], free["reference_gap_pp"]) < design.TOL
    assert free["rmse_pp"] <= r["rmse_pp"] + 1.0e-6
    return free


def run_one(key, r, reference):
    name = key.replace("/", "_")
    path = HERE / ("references" if reference else "validation") / name
    sha = core.digest(BASE / "fits.json")
    stamp = path.with_suffix(".json")
    file = path.with_suffix(".csv")
    if stamp.exists():
        info = core.read(stamp)
        assert info["inputs"] == sha and (reference or core.digest(file) == info["sha"])
        return key
    if reference:
        fit = free_fit(key, r)
        design.write_json(stamp, dict(inputs=sha, fit=fit))
    else:
        row, q = mc.compare(design.HERE, r, SIM, reprice=False)
        q.to_csv(file, index=False)
        design.write_json(stamp, dict(inputs=sha, sha=core.digest(file), row=row))
    return key


class Locals(Enum):
    ALL = "all"
    REFERENCES = "references"
    MC = "mc"


def run_local(local=Locals.ALL, workers=10):
    stage = local.value
    source = core.read(BASE / "fits.json")["fits"]
    old = core.read(OLD / "fits.json")
    assert len(source) == 266 and set(source) == set(old["fits"]) and len(old["reference"]) == 7
    assert (
        core.digest(BASE / "fits.json")
        == core.read(BASE / "run_record.json")["outputs_sha256_relative_to_here"]["fits.json"]
    )
    assert asdict(SIM) == core.read(OLD / "monte_carlo/section_7_5.json")["simulation"]
    assert set(study.environment()["threads"].values()) == {"1"}
    for folder in ["references", "validation"]:
        (HERE / folder).mkdir(exist_ok=True)
    jobs = []
    if stage != "mc":
        jobs.extend((k, source[k], True) for k in old["reference"])
    if stage != "references":
        jobs.extend((k, r, False) for k, r in source.items())
    errors = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        todo = {pool.submit(run_one, *job): (job[0], job[2]) for job in jobs}
        for i, task in enumerate(as_completed(todo), 1):
            key, ref = todo[task]
            try:
                task.result()
                if ref or i % 20 == 0 or i == len(jobs):
                    print(i, len(jobs), "Feller" if ref else "MC", key, flush=True)
            except Exception as exc:
                errors[(key, ref)] = repr(exc)
                print("ERROR", key, ref, repr(exc), flush=True)
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--stage", choices=["all", "references", "mc"], default="all")
    args = parser.parse_args()
    run_local(Locals(args.stage), args.workers)
