"""Matched four-surface calibration benchmarks and input checks.

The PDE routines are generic over market labels. Reuse the existing 0.01 / 5
optimiser while keeping all study files separate from the original archives.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from enum import Enum
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from ..calibration_pde_tlt_theta01_volvol5_20261216 import run_fits as pde
from ..calibration_pde_tlt_theta01_volvol5_20261216.run_fits import (
    BOUNDS, MODEL, SOLVER, pilot,
)

HERE = Path(__file__).resolve().parent
LABELS = tuple(pilot.CASES)


def output(label, method):
    return HERE / f"{pilot.CASES[label].stem}_{method}.json"


def load(label):
    """Check original quotes and physical speeds before any pricing or scoring."""
    s, h, _ = pde.previous.previous.inputs(label)
    assert s.hist == h["physical"] and s.hashes == h["input_hashes"]
    assert h["status"] == "completed"
    np.testing.assert_equal(BOUNDS[0], [.025, .01, -3., .2])
    np.testing.assert_equal(BOUNDS[1], [.8, 1., 3., 5.])
    return s, h


def metadata(s, method):
    heston = method == "heston"
    model = "Heston" if heston else MODEL
    return dict(
        market=s.case.label, date=s.case.date, method=method, model=model,
        physical=s.hist, input_hashes=s.hashes, environment=pilot.environment(),
        parameter_order=pilot.FIELDS[model], quote_counts=[len(g) for g in s.groups],
        days=365*s.chain.ttms, solver=pilot.SOLVER if heston else SOLVER,
        bounds=pilot.BOUNDS[model] if heston else BOUNDS,
        objective="Midpoint IV RMSE in pp, equal expiry and uniform within-expiry weights",
    )


def select(s, method, runs):
    """Both data-driven starts must provide a usable complete vector."""
    model = "Heston" if method == "heston" else MODEL
    valid = [r for r in runs if r["valid"]]
    if not valid:
        raise ArithmeticError(f"No valid start for {s.case.label} {method}")
    best = min(valid, key=lambda r: r["rmse_pp"])
    return best, dict(
        winning_start=best["id"], runs=runs,
        agreement=pilot.compare_starts(model, runs, best),
    )


def save(path, data):
    """Retry a transient OneDrive lock during atomic checkpoint replacement."""
    for i in range(12):
        try:
            pilot.write(path, data)
            return
        except PermissionError:
            if i == 11:
                raise
            sleep(.1*(i+1))


def benchmark(label, resume=False):
    """Measure both Heston starts and both PDE starts plus PDE refinement."""
    s, prior_h = load(label)
    for method in ("heston", "pde"):
        heston = method == "heston"
        model = "Heston" if heston else MODEL
        rec = metadata(s, method)
        path = output(label, method)
        runs = []
        if resume and path.is_file():
            old = pilot.read(path)
            assert old["input_hashes"] == s.hashes and old["physical"] == s.hist
            assert old["environment"] == rec["environment"] and old["solver"] == rec["solver"]
            np.testing.assert_equal(old["bounds"], [v.tolist() for v in rec["bounds"]])
            if old["status"] == "completed":
                continue
            runs = old["runs"]
            for r in runs:
                np.testing.assert_equal(r["start"], pilot.start_vectors(s, model)[r["id"]])
                r["x"] = np.array(r["x"])
        for key, x0 in pilot.start_vectors(s, model).items():
            if any(r["id"] == key for r in runs):
                continue
            r = pilot.optimize(label, model, key) if heston else pde.optimize(label, key, x0)
            runs.append(r)
            save(path, dict(rec, status="search", runs=runs))
        best, selected = select(s, method, runs)
        rec.update(selected)
        if heston:
            fit = best
            steps = runs
        else:
            rec.update(status="refining")
            save(path, rec)
            fit = pde.optimize(label, "refine", best["x"])
            steps = runs+[fit]
            rec.update(refinement=fit)
        rec.update(
            parameters=fit["parameters"], active_bounds=fit["active_bounds"],
            optimizer_seconds=sum(r["seconds"] for r in steps),
            calls=sum(r["calls"] for r in steps), status="checking",
        )
        save(path, rec)
        t = perf_counter()
        if heston:
            final = pilot.validate_heston(s, pilot.parameters(s, model, fit["x"]))
            np.testing.assert_allclose(
                final["rmse_pp"], prior_h["final"]["rmse_pp"], rtol=0, atol=1e-7,
            )
        else:
            final = pde.evaluate(s, fit["x"], pilot.GRID)
            if label in pde.LABELS:
                old = pilot.read(pde.fit_path(s.case))
                assert s.hashes == old["input_hashes"] and s.hist == old["physical"]
                np.testing.assert_equal(old["bounds"], [b.tolist() for b in BOUNDS])
                np.testing.assert_allclose(
                    final["rmse_pp"], old["final"]["rmse_pp"], rtol=0, atol=1e-7,
                )
        rec.update(
            final=final, validation_seconds=perf_counter()-t,
            status="completed" if all(r["success"] for r in steps) else "check convergence",
        )
        save(path, rec)
        print(label, method, rec["status"], final["rmse_pp"], rec["optimizer_seconds"], flush=True)


class Locals(Enum):
    BENCHMARKS = 1


def run_local(local: Locals = Locals.BENCHMARKS):
    """One process per surface, serial starts. Exclude worker setup and warm-up calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", choices=LABELS)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    labels = [args.snapshot] if args.snapshot else list(LABELS)
    checks = pilot.validated_checks()
    if local is Locals.BENCHMARKS:
        for label in labels:
            assert checks["K3"][label]["passed"]
            assert load(label)[1]["environment"] == checks["environment"]
        with ProcessPoolExecutor(max_workers=len(labels)) as pool:
            list(pool.map(benchmark, labels, [args.resume]*len(labels)))


if __name__ == '__main__':
    run_local(local=Locals.BENCHMARKS)
