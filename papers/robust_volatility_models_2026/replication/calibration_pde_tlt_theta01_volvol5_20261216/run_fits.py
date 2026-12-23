"""Refit TLT and TLT+ by PDE with theta >= 0.01 and volvol <= 5.

Reuse the previous inputs, pricing engine, grids, starts, weights and solver settings.
No code or results are written to the reference studies.
"""
from __future__ import annotations

from enum import Enum
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from ..calibration_pde_fixed_kappa_volvol8_20261216 import run_fits as previous
from ..calibration_pde_fixed_kappa_20261216.run_fits import (
    COARSE, FIELDS, MEDIUM, MODEL, SOLVER, Record, evaluate, fit_path as cap3_path, pilot,
)

HERE = Path(__file__).resolve().parent
BOUNDS = tuple(limit.copy() for limit in previous.BOUNDS)
LABELS = ("TLT", "TLT+")
BOUNDS[0][FIELDS.index("theta")] = .01
BOUNDS[1][FIELDS.index("volvol")] = 5.


def fit_path(case: pilot.Case) -> Path:
    return HERE / f"{case.stem}_logsv_pde_fit.json"


def active_bounds(x: np.ndarray) -> list[str]:
    """The original relative distance rule, evaluated on the new box."""
    low, high = BOUNDS
    distances = np.minimum(x - low, high - x) / (high - low)
    return [name for name, d in zip(FIELDS, distances, strict=True) if d < 1e-4]


def inputs(label: str) -> tuple[pilot.Surface, Record, Record, Record, Record]:
    """Match the two earlier PDE studies and the pilot to the frozen TLT chains."""
    if label not in LABELS:
        raise ValueError("This study covers the two TLT snapshots only")
    surface, heston, expansion, cap3 = previous.inputs(label)
    case = surface.case
    old = pilot.read(previous.fit_path(case))
    if (old["status"] != "completed" or old["snapshot"] != label
            or old["date"] != case.date or old["physical"] != surface.hist
            or old["input_hashes"] != surface.hashes or old["solver"] != SOLVER
            or old["parameter_order"] != list(FIELDS)
            or old["quote_counts"] != heston["quote_counts"]
            or old["expiry_ids"] != list(surface.chain.ids)):
        raise ValueError(f"{label} unmatched PDE reference")
    for name, digest in old["benchmark_hashes"].items():
        if pilot.digest(pilot.fit_path(case, name)) != digest:
            raise ValueError(f"{label} {name} benchmark changed")
    if old["cap3_sha256"] != pilot.digest(cap3_path(case)):
        raise ValueError("The cap-3 benchmark changed after the cap-8 study")
    np.testing.assert_equal(old["bounds"], [[.025, .025, -3., .2], [.8, 1., 3., 8.]])
    np.testing.assert_equal(BOUNDS[0], [.025, .01, -3., .2])
    np.testing.assert_equal(BOUNDS[1], [.8, 1., 3., 5.])
    np.testing.assert_equal(old["final"]["grid"], asdict(pilot.GRID))
    np.testing.assert_equal(old["refinement"]["grid"], asdict(MEDIUM))
    starts = pilot.start_vectors(surface, MODEL)
    for run in old["runs"]:
        np.testing.assert_equal(run["start"], starts[run["id"]])
        np.testing.assert_equal(run["grid"], asdict(COARSE))
    for key in ("kappa1", "kappa2"):
        np.testing.assert_equal(old["parameters"][key], surface.hist[key])
    scored = pilot.score(surface, pilot.flat(old["final"]["ivols"]))
    for key in ("rmse_pp", "per_slice_rmse_pp", "inside_count", "per_slice_inside_percent"):
        np.testing.assert_allclose(
            scored[key], old["final"][key],
            rtol=0,
            atol=1e-10,
        )
    return surface, heston, expansion, cap3, old


def optimize(label: str, stage: str, x0: np.ndarray) -> Record:
    """One bounded run with fixed historical speeds and all retained quotes."""
    surface = pilot.load_chain(pilot.CASES[label])
    grid, budget = (MEDIUM, 70) if stage == "refine" else (COARSE, 100)
    scale = 100 * np.sqrt(surface.weights)
    calls = 0
    invalid = 0
    last_error = None

    def residual(x: np.ndarray) -> np.ndarray:
        nonlocal calls, invalid, last_error
        calls += 1
        try:
            values = evaluate(surface, x, grid)
        except (FloatingPointError, ValueError, OverflowError) as exc:
            invalid += 1
            last_error = str(exc)
            return np.full(surface.mid.size, 1000.)
        if calls % 40 == 0:
            print(label, stage, calls, "calls", round(values["rmse_pp"], 7), flush=True)
        return scale * (pilot.flat(values["ivols"]) - surface.mid)

    warm = evaluate(surface, x0, grid)
    print(label, stage, "initial", round(warm["rmse_pp"], 7), flush=True)
    t0 = perf_counter()
    result = least_squares(
        fun=residual,
        x0=x0,
        bounds=BOUNDS,
        max_nfev=budget,
        **SOLVER,
    )
    elapsed = perf_counter() - t0
    valid = not np.all(result.fun == 1000.)
    if not valid:
        raise ArithmeticError(f"Invalid terminal point for {label} {stage}")
    rmse = float(np.linalg.norm(result.fun))
    print(label, stage, "done", rmse, result.x, result.nfev, result.success, flush=True)
    return {
        "id": stage,
        "start": x0,
        "start_rmse_pp": warm["rmse_pp"],
        "grid": asdict(grid),
        "max_nfev": budget,
        "x": result.x,
        "parameters": pilot.pde_calibration.parameter_dict(
            pilot.parameters(surface, MODEL, result.x)
        ),
        "active_bounds": active_bounds(result.x),
        "rmse_pp": rmse,
        "status": int(result.status),
        "success": bool(result.success),
        "message": result.message,
        "valid": valid,
        "optimality": result.optimality,
        "nfev": result.nfev,
        "njev": result.njev,
        "calls": calls,
        "invalid_calls": invalid,
        "last_error": last_error,
        "seconds": elapsed,
    }


def finish(label: str, runs: list[Record], workers: int) -> None:
    """Refine the lower-error start and check resolution at the identical vector."""
    surface, heston, expansion, cap3, old = inputs(label)
    case = surface.case
    path = fit_path(case)
    best = min(runs, key=lambda r: r["rmse_pp"])
    record = {
        "snapshot": label,
        "date": case.date,
        "model": MODEL,
        "pricer": "log-volatility transform PDE, MMA, flat backbone",
        "environment": pilot.environment(),
        "input_hashes": surface.hashes,
        "benchmark_hashes": {
            name: pilot.digest(pilot.fit_path(case, name)) for name in ("Heston", MODEL)
        },
        "cap3_sha256": old["cap3_sha256"],
        "cap8_sha256": pilot.digest(previous.fit_path(case)),
        "physical": surface.hist,
        "expiry_ids": list(surface.chain.ids),
        "days": 365 * surface.chain.ttms,
        "quote_counts": [len(g) for g in surface.groups],
        "parameter_order": FIELDS,
        "bounds": BOUNDS,
        "solver": SOLVER,
        "objective": expansion["objective"],
        "max_workers": workers,
        "runs": runs,
        "winning_start": best["id"],
        "K4": pilot.compare_starts(MODEL, runs, best),
        "status": "refining",
    }
    pilot.write(path, record)
    refinement = optimize(label, "refine", best["x"])
    x = refinement["x"]
    record.update(
        refinement=refinement,
        parameters=refinement["parameters"],
        active_bounds=refinement["active_bounds"],
        runtime_seconds=sum(r["seconds"] for r in runs) + refinement["seconds"],
        status="validating",
    )
    pilot.write(path, record)
    medium = evaluate(surface, x, MEDIUM)
    final = evaluate(surface, x, pilot.GRID)
    np.testing.assert_allclose(
        medium["rmse_pp"], refinement["rmse_pp"],
        rtol=0,
        atol=1e-10,
    )
    errors = [
        100 * np.abs(m - f) for m, f in zip(medium["ivols"], final["ivols"], strict=True)
    ]
    record.update(
        medium=medium,
        final=final,
        grid_check={
            "max_iv_change_pp": max(np.max(e) for e in errors),
            "per_slice_max_iv_change_pp": [np.max(e) for e in errors],
            "rmse_change_pp": final["rmse_pp"] - medium["rmse_pp"],
            "max_price_change_bpF": 1e4 * np.max(np.abs(
                pilot.flat(medium["prices"]) - pilot.flat(final["prices"])
            )),
        },
        rmse_change_pp={
            "vs_cap3": final["rmse_pp"] - cap3["final"]["rmse_pp"],
            "vs_cap8": final["rmse_pp"] - old["final"]["rmse_pp"],
            "vs_heston": final["rmse_pp"] - heston["final"]["rmse_pp"],
            "vs_expansion": final["rmse_pp"] - expansion["final"]["rmse_pp"],
            "vs_expansion_repriced": final["rmse_pp"] - expansion["pde"]["rmse_pp"],
        },
        status=("completed" if all(r["success"] for r in runs + [refinement])
                else "check convergence"),
    )
    pilot.write(path, record)
    print(label, "fine PDE", final["rmse_pp"], record["grid_check"], flush=True)


def run(labels: list[str], workers: int) -> None:
    checks = pilot.validated_checks()
    starts = {}
    for label in labels:
        if not checks["K3"][label]["passed"]:
            raise ValueError(f"{label} archived PDE control failed")
        surface, heston, expansion, cap3, old = inputs(label)
        for record in (heston, expansion, cap3, old):
            if record["environment"] != checks["environment"]:
                raise ValueError(f"{label} environment mismatch")
        starts[label] = pilot.start_vectors(surface, MODEL)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(optimize, label, key, x): label
            for label in labels for key, x in starts[label].items()
        }
        partial = {label: [] for label in labels}
        finishing = []
        for job in as_completed(pending):
            label = pending[job]
            runs = partial[label]
            runs.append(job.result())
            runs.sort(key=lambda r: r["id"])
            pilot.write(fit_path(pilot.CASES[label]), {
                "snapshot": label,
                "runs": runs,
                "status": "coarse search",
            })
            if len(runs) == 2:
                finishing.append(pool.submit(finish, label, runs, workers))
        for job in as_completed(finishing):
            job.result()


def _cli_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", choices=list(LABELS))
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
    )
    return parser


class Locals(Enum):
    FITS = 1


def run_local(local: Locals, *, options=None):
    if local is not Locals.FITS:
        raise ValueError(f'Unknown local case: {local}')
    if options is not None:
        args = options
    elif __name__ == '__main__' and len(sys.argv) > 1:
        args = _cli_parser().parse_args()
    else:
        args = argparse.Namespace(
            snapshot=None,
            workers=1,
        )
    if args.workers < 1:
        _cli_parser().error("workers must be positive")
    run(
        labels=[args.snapshot] if args.snapshot else list(LABELS),
        workers=args.workers,
    )


if __name__ == '__main__':
    run_local(local=Locals.FITS)
