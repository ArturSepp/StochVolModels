"""Match the TLT expansion and PDE searches on the same four-dimensional box.

Run as a module from the repository root. All reference bundles are read-only.
"""
from __future__ import annotations

from enum import Enum
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from ..calibration_pde_tlt_theta01_volvol5_20261216 import run_fits as reference
from ..calibration_pde_tlt_theta01_volvol5_20261216.run_fits import (
    BOUNDS, FIELDS, LABELS, MODEL, Record, active_bounds, pilot,
)

HERE = Path(__file__).resolve().parent
STARTS = ("A", "B", "E")


def path(label: str, suffix: str) -> Path:
    return HERE / f"{pilot.CASES[label].stem}_{suffix}.json"


def vector(record: Record) -> np.ndarray:
    return np.array([record["parameters"][name] for name in FIELDS])


def inputs(label: str) -> tuple[pilot.Surface, Record, Record, Record]:
    surface, heston, archived, _, _ = reference.inputs(label)
    pde = pilot.read(reference.fit_path(surface.case))
    if (surface.hist != pde["physical"] or pde["input_hashes"] != surface.hashes
            or pde["expiry_ids"] != list(surface.chain.ids)
            or pde["status"] != "completed" or pde["parameter_order"] != list(FIELDS)):
        raise ValueError(f"Unmatched fixed-speed PDE record for {label}")
    np.testing.assert_equal(pde["bounds"], [b.tolist() for b in BOUNDS])
    np.testing.assert_equal(BOUNDS[0], [.025, .01, -3., .2])
    np.testing.assert_equal(BOUNDS[1], [.8, 1., 3., 5.])
    for k in ("kappa1", "kappa2"):
        np.testing.assert_equal(pde["parameters"][k], archived["parameters"][k])
    for name in (MODEL, "Heston"):
        if pde["benchmark_hashes"][name] != pilot.digest(pilot.fit_path(surface.case, name)):
            raise ValueError(f"{label} benchmark changed")
    for run in archived["runs"]:
        np.testing.assert_equal(run["settings"], pilot.fourier_settings(surface.chain))
    return surface, heston, archived, pde


def metadata(label: str) -> Record:
    s, heston, archived, pde = inputs(label)
    return {
        "snapshot": label,
        "date": s.case.date,
        "environment": pilot.environment(),
        "physical": s.hist,
        "input_hashes": s.hashes,
        "benchmark_hashes": pde["benchmark_hashes"],
        "pde_sha256": pilot.digest(reference.fit_path(s.case)),
        "bounds": BOUNDS,
        "parameter_order": FIELDS,
        "expiry_ids": pde["expiry_ids"],
        "days": pde["days"],
        "quote_counts": pde["quote_counts"],
        "objective": pde["objective"],
        "benchmarks_pp": {
            "Heston": heston["final"]["rmse_pp"],
            "old_expansion": archived["final"]["rmse_pp"],
            "old_repriced": archived["pde"]["rmse_pp"],
            "direct_pde": pde["final"]["rmse_pp"],
        },
    }


@lru_cache(maxsize=2)
def market(label: str) -> tuple[pilot.Surface, Record]:
    surface = pilot.load_chain(pilot.CASES[label])
    return surface, pilot.fourier_settings(surface.chain)


def price(label: str, x: np.ndarray) -> tuple[np.ndarray, str | None]:
    """One unmodified SECOND, spot-measure, flat-backbone package valuation."""
    s, settings = market(label)
    try:
        params = pilot.parameters(s, MODEL, x)
        iv = pilot.expansion(s.chain, params, settings)
        if iv.shape != s.mid.shape or not np.isfinite(iv).all() or np.any(iv <= 0):
            raise ValueError("Invalid model IV")
        return 100 * np.sqrt(s.weights) * (iv - s.mid), None
    except (ValueError, FloatingPointError, OverflowError) as exc:
        return np.full(s.mid.size, 1000.), str(exc)


def optimize(
    label: str,
    key: str,
    start: np.ndarray,
    engines: ProcessPoolExecutor,
    differences: ThreadPoolExecutor,
) -> Record:
    """Keep SciPy's original two-point differences, pricing trial vectors in processes."""
    solver = pilot.REFINEMENT if key == "refine" else pilot.SOLVER
    lock = Lock()
    calls = invalid = 0
    last_error = None
    initial = None

    def residual(x: np.ndarray) -> np.ndarray:
        nonlocal calls, invalid, last_error, initial
        values, error = engines.submit(price, label, x).result()
        with lock:
            calls += 1
            if error:
                invalid += 1
                last_error = error
            if calls == 1:
                if error:
                    raise ArithmeticError(f"{label} {key} invalid start: {error}")
                initial = float(np.linalg.norm(values))
            if calls == 1 or calls % 40 == 0:
                print(label, key, calls, "calls", round(np.linalg.norm(values), 8), flush=True)
        return values

    t0 = perf_counter()
    opt = least_squares(
        fun=residual,
        x0=start,
        bounds=BOUNDS,
        workers=differences.map,
        **solver,
    )
    elapsed = perf_counter() - t0
    s, settings = market(label)
    if np.all(opt.fun == 1000.):
        raise ArithmeticError(f"{label} {key} no valid final point")
    result = {
        "id": key,
        "start": start,
        "start_rmse_pp": initial,
        "solver": solver,
        "settings": settings,
        "x": opt.x,
        "parameters": pilot.october.pdict(pilot.parameters(s, MODEL, opt.x)),
        "active_bounds": active_bounds(opt.x),
        "status": int(opt.status),
        "success": bool(opt.success),
        "message": opt.message,
        "valid": True,
        "optimality": opt.optimality,
        "nfev": opt.nfev,
        "njev": opt.njev,
        "calls": calls,
        "invalid_calls": invalid,
        "last_error": last_error,
        "seconds": elapsed,
        "rmse_pp": float(np.linalg.norm(opt.fun)),
    }
    pilot.write(path(label, "start_" + key), result)
    print(label, key, "done", result["rmse_pp"], opt.x, opt.nfev, opt.success, flush=True)
    return result


def assemble(label: str, runs: list[Record], workers: int) -> Record:
    """Check the old objective at the saved vector and select the best start."""
    s, _, old, _ = inputs(label)
    best = min(runs, key=lambda r: r["rmse_pp"])
    by_id = {run["id"]: run for run in runs}
    np.testing.assert_allclose(
        by_id["E"]["start_rmse_pp"], old["final"]["rmse_pp"],
        rtol=0,
        atol=1e-9,
    )
    record = metadata(label)
    record.update(
        pricer="LogSV SECOND, MMA, flat backbone, fixed Fourier grid",
        price_workers=workers,
        runs=runs,
        winning_start=best["id"],
        original_starts_agree=pilot.compare_starts(
            MODEL, runs[:2], min(runs[:2], key=lambda r: r["rmse_pp"])
        ),
        status="refining",
    )
    destination = path(label, "expansion_fit")
    pilot.write(destination, record)
    return record


def calibrate(
    label: str,
    workers: int,
    engines: ProcessPoolExecutor,
    differences: ThreadPoolExecutor,
) -> None:
    surface, _, old, pde = inputs(label)
    starts = pilot.start_vectors(surface, MODEL)
    starts["E"] = vector(old)
    for run in pde["runs"]:
        np.testing.assert_equal(starts[run["id"]], run["start"])
    with ThreadPoolExecutor(max_workers=len(STARTS)) as tasks:
        pending = {
            k: tasks.submit(optimize, label, k, starts[k], engines, differences)
            for k in STARTS
        }
        runs = [pending[k].result() for k in STARTS]
    record = assemble(label, runs, workers)
    best = min(runs, key=lambda r: r["rmse_pp"])
    refined = optimize(label, "refine", best["x"], engines, differences)
    record.update(
        refinement=refined,
        parameters=refined["parameters"],
        active_bounds=refined["active_bounds"],
        status="validating",
    )
    destination = path(label, "expansion_fit")
    pilot.write(destination, record)
    params = pilot.parameters(surface, MODEL, refined["x"])
    fit, reprice = pilot.validate_logsv(surface, params, refined["settings"])
    np.testing.assert_allclose(
        fit["rmse_pp"], refined["rmse_pp"],
        rtol=0,
        atol=1e-9,
    )
    np.testing.assert_equal(reprice["grid"], pde["final"]["grid"])
    record.update(
        final=fit,
        pde=reprice,
        status="completed" if refined["success"] else "check convergence",
    )
    pilot.write(destination, record)
    print(label, "expansion", fit["rmse_pp"], "PDE", reprice["rmse_pp"], flush=True)


def warm() -> None:
    """Warm the package functions in each process. Reported elapsed times include startup."""
    s, _ = market("TLT+")
    _, error = price("TLT+", vector(pilot.read(pilot.fit_path(s.case, MODEL))))
    if error:
        raise ArithmeticError(error)


def expansion_runs(labels: list[str], workers: int) -> None:
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=warm,
    ) as engines:
        with ThreadPoolExecutor(max_workers=workers) as differences:
            with ThreadPoolExecutor(max_workers=len(labels)) as tasks:
                jobs = [
                    tasks.submit(calibrate, label, workers, engines, differences)
                    for label in labels
                ]
                for job in as_completed(jobs):
                    job.result()


def _cli_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", choices=LABELS)
    parser.add_argument(
        "--workers",
        type=int,
        default=10,
    )
    return parser


class Locals(Enum):
    EXPANSION = 1


def run_local(local: Locals, *, options=None):
    if local is not Locals.EXPANSION:
        raise ValueError(f'Unknown local case: {local}')
    if options is not None:
        args = options
    elif __name__ == '__main__' and len(sys.argv) > 1:
        args = _cli_parser().parse_args()
    else:
        args = argparse.Namespace(
            snapshot=None,
            workers=10,
        )
    if args.workers < 1:
        _cli_parser().error("Expected positive worker count")
    labels = [args.snapshot] if args.snapshot else list(LABELS)
    checks = pilot.validated_checks()
    for label in labels:
        _, heston, archived, pde = inputs(label)
        if not checks["K3"][label]["passed"]:
            raise ArithmeticError(f"Failed archived PDE check for {label}")
        for record in (heston, archived, pde):
            if record["environment"] != checks["environment"]:
                raise ValueError(f"{label} environment mismatch")
    expansion_runs(labels, args.workers)


if __name__ == '__main__':
    run_local(local=Locals.EXPANSION)
