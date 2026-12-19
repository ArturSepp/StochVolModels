"""Matched SPXW Heston comparison and Risk Lab SPX valuation checks."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from enum import Enum, auto
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

from ..calibration_grid_report_20261219 import reprice as grid
from ..calibration_panel_20261217 import design, monte_carlo as mc, study
from ..one_factor_sv import study as core
from ..spx_risklab_calibration_20261219 import calibrate as spx

HERE = Path(__file__).resolve().parent
KEY = "SPXW/Heston"
SIM = mc.Simulation()


def source() -> dict:
    """Verify the frozen 63 fits against the panel, quotes and dated SPY histories."""
    cases, _, hashes = spx.inputs()
    records = core.read(spx.OUT)
    digest = core.read(spx.HERE / "run_record.json")["output_sha256_relative_to_here"]
    core.require(core.digest(spx.OUT) == digest["fits.json"], "Changed SPX inputs")
    spx.verify_completed(records, cases, hashes)
    core.require(set(study.environment()["threads"].values()) == {"1"}, "Use one BLAS thread")
    return records


def on_grid(r: dict) -> dict:
    """Use the paper's calibration grid and independently verify the finer-grid deviation."""
    calc = grid.reprice(r)
    z = grid.report_record(r, calc)
    core.require(calc["shape"] and z["reference_gap_pp"] < design.TOL, r["market"])
    core.require(abs(z["grid_gap_pp"] - r["optimizer_gap_pp"]) < 1e-10, "Grid replay")
    core.require(z["grid_gap_pp"] < design.TOL, "Finer grid")
    return z


def free_heston(data: dict) -> None:
    """Relax only the Feller inequality. Keep the model's box and two-start rule."""
    start = perf_counter()
    case = data["design"]["SPXW"]
    base = data["fits"][KEY]
    # The original panel schedules only GLD as a new unrestricted reference.
    # Use the identical free-reference path for SPXW within this call.
    with patch.dict(study.cases(), {"SPXW": case}), patch.object(study, "FREE", KEY):
        free = study.calibrate(KEY, free=True)
    core.require(free["status"] == base["status"] == "validated", "Heston validation")
    core.require(base["impose_feller"] and not free["impose_feller"], "Feller switch")
    for k in ("physical", "source", "quotes", "date", "bounds", "market", "model"):
        core.require(base[k] == free[k], k)
    core.require(all(t["success"] for t in free["attempts"][-1]["runs"]), "Starts")
    a, b = on_grid(base), on_grid(free)
    s = core.surface(design.HERE, "SPXW")
    audit = {}
    for label, fit in (("constrained", a), ("free", b)):
        p = fit["parameters"]
        usage = p["volvol"]**2 / (2 * p["kappa"] * p["theta"])
        ref = design.score(s, np.asarray(fit["reference_iv"]))["rmse_pp"]
        audit[label] = dict(usage=usage, analytical_rmse=ref)
    cost = a["rmse_pp"] - b["rmse_pp"]
    refcost = audit["constrained"]["analytical_rmse"] - audit["free"]["analytical_rmse"]
    core.require(abs(cost - refcost) < 2 * design.TOL, "Analytical cost")
    result = dict(constrained=a, free=b, analytical=audit, cost_pp=cost,
                  analytical_cost_pp=refcost, seconds=perf_counter()-start,
                  environment=study.environment(), input_sha256=core.digest(spx.OUT))
    design.write_json(HERE / "spxw_heston.json", result)
    print(a["rmse_pp"], b["rmse_pp"], cost, refcost, audit, flush=True)


def check_spx(r: dict) -> tuple[dict, pd.DataFrame]:
    """Run the same conditional simulation against the new calibration-grid prices."""
    z = on_grid(r)
    _, q = mc.compare(design.HERE, z, SIM, reprice=False)
    return z, q


def update_mc(data: dict, workers: int) -> None:
    """Refresh the 63 changed cells only, with the original seed and time mesh."""
    start = perf_counter()
    core.require(asdict(SIM) == core.read(grid.MC_OUT / "section_7_5.json")["simulation"],
                 "Simulation settings")
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(check_spx, r): k for k, r in data["fits"].items()}
        for job in as_completed(jobs):
            results[jobs[job]] = job.result()
            if len(results) % 10 == 0 or len(results) == len(jobs):
                print(len(results), "of 63 SPX repricings", flush=True)
    fits = {k: results[k][0] for k in sorted(results)}
    quotes = pd.concat([results[k][1] for k in sorted(results)], ignore_index=True)
    core.require(len(quotes) == 5145, "SPX contract comparisons")
    quotes.to_csv(HERE / "spx_mc.csv", index=False)
    design.write_json(HERE / "spx_grid.json", dict(
        fits=fits, simulation=asdict(SIM), seconds=perf_counter()-start,
        environment=study.environment(), input_sha256=core.digest(spx.OUT),
        mc_sha256=core.digest(HERE / "spx_mc.csv"),
    ))


class Locals(Enum):
    HESTON = auto()
    MONTE_CARLO = auto()


def run_local(local: Locals, workers: int = 7) -> None:
    data = source()
    if local == Locals.HESTON:
        free_heston(data)
    elif local == Locals.MONTE_CARLO:
        update_mc(data, workers)
    else:
        raise ValueError(local)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=list(Locals.__members__))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    run_local(Locals[args.job], args.workers)
