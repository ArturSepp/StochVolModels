"""Refit four frozen OCA chains with historical mean reversion, then audit prices.

Run from the repository root. All pilot records, figures and tables are local
to this directory. See README.md for inputs and reproduction commands.
"""
from __future__ import annotations

from enum import Enum
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from stochvolmodels import HestonParams, LogSvParams, LogSVPricer, OptionChain
from stochvolmodels.models.logsv.affine_expansion import ExpansionOrder
from stochvolmodels.utils.mgf_pricer import get_phi_grid_size
from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.calibration import (
    pde_calibration,
)
from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification.logvol_pde import (
    PdeGrid,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = HERE.parents[3]
ORIGINAL = ROOT / "calibration_fits_20261029"
POSITIVE = ROOT / "calibration_positive_skew_20261031"
PDE = ROOT / "calibration_pde_20261029"
PHYSICAL = ROOT / "cross_asset_physical_pricing_20261124"
BENCHMARK = ROOT / "logsv_pricing_audit_20261029/surface_benchmarks.json"

# The two October loaders use sibling imports. Only import the existing
# single-chain pricing functions, never the original estimation entry points.
sys.path.insert(0, str(ORIGINAL))
try:
    import pricing_engine as engine
    import run_calibrations as october
    from validate_fits import heston_reference
    positive = import_module(
        "papers.robust_volatility_models_2026.replication."
        "calibration_positive_skew_20261031.run_calibrations"
    )
finally:
    sys.path.pop(0)

Record = dict[str, Any]
PRICER = LogSVPricer()
GRID = PdeGrid(
    space_nodes=1601,
    time_steps=1024,
    logvol_halfwidth=6.0,
    quadrature_order=64,
    cutoff=1600.0,
)


@dataclass(frozen=True)
class Case:
    """Frozen market, physical input, rounded checks and historical start heuristic."""

    label: str
    physical: Path
    expected: tuple[float, float, float, float]
    beta_start: float
    heston_target: float

    @property
    def stem(self) -> str:
        return self.label.lower().replace("+", "_positive")

    @property
    def ticker(self) -> str:
        return self.label.rstrip("+")

    @property
    def date(self) -> str:
        return "2024-08-02" if self.label == "TLT+" else "2026-07-15"

    @property
    def archive(self) -> Path:
        return POSITIVE if self.label == "TLT+" else PDE

    @property
    def source(self) -> Path:
        return POSITIVE if self.label == "TLT+" else ORIGINAL


CASES = {
    case.label: case for case in (
        Case("SPXW", ROOT / "spx_physical_pricing_20261124/physical.json",
             (5.615455, 11.133289, .179338, 7.6121), -2., .698),
        Case("GLD", PHYSICAL / "gld_physical.json",
             (1.537365, 16.463827, .170176, 4.3391), -.5, .477),
        Case("TLT", PHYSICAL / "tlt_physical.json",
             (.570530, 21.084540, .146607, 3.6617), -.8, .458),
        Case("TLT+", PHYSICAL / "tlt_positive_physical.json",
             (.608639, 15.353681, .151423, 2.9335), -.8, .796),
    )
}


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, obj: Record) -> None:
    text = json.dumps(
        obj,
        default=october.serial,
        indent=2,
        allow_nan=False,
    )
    temp = path.with_suffix(".tmp")
    temp.write_text(text + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def environment() -> Record:
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        text=True,
    ).strip()
    return {
        "commit": commit,
        "interpreter": sys.executable,
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("stochvolmodels", "numpy", "scipy", "pandas")},
    }


def flat(arrays: Iterable[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.asarray(x) for x in arrays])


def physical(case: Case) -> Record:
    values = read(case.physical)["parameters"]
    hist = {k: float(values[k]) for k in ("kappa1", "kappa2", "theta", "beta", "epsilon")}
    np.testing.assert_allclose(
        [hist[k] for k in ("kappa1", "kappa2", "theta")],
        case.expected[:3],
        rtol=0,
        atol=1e-5,
    )
    if not (hist["kappa1"] <= 10 and hist["kappa2"] >= 3):
        raise ValueError(f"{case.label} historical speeds violate the pilot design")
    hist["kappa"] = hist["kappa1"] + hist["kappa2"] * hist["theta"]
    # Check the implied speed from the six-place inputs, then its four-place display.
    k1, k2, theta_p, displayed = case.expected
    np.testing.assert_allclose(
        [hist["kappa"], round(hist["kappa"], 4)],
        [k1 + k2 * theta_p, displayed],
        rtol=0,
        atol=1e-5,
    )
    return hist


@dataclass
class Surface:
    case: Case
    chain: OptionChain
    groups: list[pd.DataFrame]
    hist: Record
    hashes: Record
    old_logsv: Record
    old_heston: Record
    weights: np.ndarray
    mid: np.ndarray


def load_chain(case: Case) -> Surface:
    """Verify the two archived quote hashes before invoking the original loader."""
    ticker = case.ticker.lower()
    source = case.source
    name = f"{ticker}_{case.date.replace('-', '')}_selected_quotes.csv"
    manifest = source / "selected_surfaces.json"
    selection, = [
        row for row in read(manifest)["cases"]
        if row["quote_file"] == name and row["date"] == case.date
    ]
    log_path = case.archive / f"{ticker}_pde_fit.json"
    hes_path = source / f"{ticker}_heston_fit.json"
    reference = case.archive / f"{ticker}_pde_checks.json"
    old_logsv = read(log_path)
    old_heston = read(hes_path)
    files = [source / name, manifest, case.physical, log_path, hes_path, reference]
    hashes = {f.relative_to(ROOT).as_posix(): digest(f) for f in files}
    if not (digest(source / name) == selection["quote_sha256"] == old_logsv["quote_sha256"]):
        raise ValueError(f"{case.label} frozen quote hash mismatch")
    if old_heston["parameters"] != read(reference)["Heston"]["parameters"]:
        raise ValueError(f"{case.label} archived Heston parameter mismatch")
    if case.label == "TLT+":
        positive.DATE = case.date
        chain, groups = positive.load_chain(case.ticker)
    else:
        chain, groups = october.load_chain(case.ticker)
    if list(chain.ids) != old_logsv["expiry_ids"] or old_heston["date"] != case.date:
        raise ValueError(f"{case.label} archive date or expiry mismatch")
    np.testing.assert_equal([len(g) for g in groups], old_heston["quote_counts"])
    np.testing.assert_equal(old_logsv["final"]["grid"], asdict(GRID))
    mid = flat(chain.get_mid_vols())
    weights = flat(np.full(len(g), 1 / (4 * len(g))) for g in groups)
    np.testing.assert_allclose(weights.sum(), 1.0)
    return Surface(case, chain, groups, physical(case), hashes, old_logsv, old_heston, weights, mid)


def fourier_settings(chain: OptionChain) -> Record:
    """Freeze the grid exactly as in the package's analytic calibration setup."""
    scaler = PRICER.set_vol_scaler(option_chain=chain)
    return {
        "vol_scaler": float(scaler),
        "max_phi": get_phi_grid_size(vol_scaler=scaler),
        "is_spot_measure": True,
        "historical_backbone_order": False,
    }


def expansion(chain: OptionChain, params: LogSvParams, settings: Record) -> np.ndarray:
    return flat(PRICER.compute_model_ivols_for_chain(
        option_chain=chain,
        params=params,
        expansion_order=ExpansionOrder.SECOND,
        **settings,
    ))


def invert(chain: OptionChain, prices: list[np.ndarray]) -> np.ndarray:
    return flat(chain.compute_model_ivols_from_chain_data(model_prices=prices))


def score(surface: Surface, iv: np.ndarray) -> Record:
    if iv.shape != surface.mid.shape or not np.isfinite(iv).all() or np.any(iv <= 0):
        raise ValueError(f"{surface.case.label} invalid final IV or missing quote")
    err = 100 * (iv - surface.mid)
    inside = (iv >= flat(surface.chain.bid_ivs)) & (iv <= flat(surface.chain.ask_ivs))
    cut = np.cumsum([len(g) for g in surface.groups])[:-1]
    return {
        "rmse_pp": np.sqrt(np.dot(surface.weights, err**2)),
        "per_slice_rmse_pp": [np.sqrt(np.mean(e**2)) for e in np.split(err, cut)],
        "inside_count": inside.sum(),
        "within_bidask_percent": 100 * inside.mean(),
        "per_slice_inside_percent": [100 * a.mean() for a in np.split(inside, cut)],
        "ivols": np.split(iv, cut),
    }


def heston_control(surface: Surface) -> Record:
    params = HestonParams(**surface.old_heston["parameters"])
    fit = engine.prices(
        chain=surface.chain,
        params=params,
        order=48,
    )
    ref = heston_reference(
        c=surface.chain,
        p=params,
    )
    result = {
        "fit_grid_pp": score(surface, invert(surface.chain, fit))["rmse_pp"],
        "reference_pp": score(surface, invert(surface.chain, ref))["rmse_pp"],
        "target_pp": surface.case.heston_target,
    }
    error = max(abs(result[k] - result["target_pp"]) for k in ("fit_grid_pp", "reference_pp"))
    result.update(
        max_error_pp=error,
        passed=bool(error <= .001),
    )
    return result


def expansion_control() -> Record:
    """Compare six unit-forward SPY calls with their saved fine-grid prices."""
    rows = sorted(
        (row for row in read(BENCHMARK) if row["case"] == "published_SPY"),
        key=lambda row: row["T"],
    )
    if len(rows) != 2 or rows[0]["parameters"] != rows[1]["parameters"]:
        raise ValueError("Expected two SPY expiries with the same parameters")
    params = LogSvParams(**rows[0]["parameters"])
    strikes = [np.array(r["strikes_over_forward"]) for r in rows]
    chain = OptionChain(
        ttms=np.array([r["T"] for r in rows]),
        forwards=np.ones(2),
        strikes_ttms=strikes,
        optiontypes_ttms=[np.full(len(k), "C") for k in strikes],
        ids=np.array(["short", "long"]),
        discfactors=np.ones(2),
        mid_ivs=[np.full(len(k), params.sigma0) for k in strikes],
    )
    settings = fourier_settings(chain)
    prices, ivs = PRICER.compute_chain_prices_with_vols(
        option_chain=chain,
        params=params,
        expansion_order=ExpansionOrder.SECOND,
        **settings,
    )
    np.testing.assert_allclose(
        flat(ivs), expansion(chain, params, settings),
        rtol=0,
        atol=1e-12,
    )
    ref = flat(r["pde_fine"] for r in rows)
    gap = 1e4 * (flat(prices) - ref)
    if gap.size != 6:
        raise ValueError("Expected six control quotes")
    return {
        "parameters": rows[0]["parameters"],
        "settings": settings,
        "maturities": chain.ttms,
        "strikes_over_forward": strikes,
        "prices": flat(prices),
        "pde_fine": ref,
        "signed_gap_bpF": gap,
        "max_gap_bpF": np.max(abs(gap)),
        "passed": bool(np.max(abs(gap)) <= .5),
    }


def controls() -> Record:
    checks = {
        "environment": environment(),
        "K1": {},
        "benchmark_sha256": digest(BENCHMARK),
        "input_hashes": {},
    }
    for case in CASES.values():
        surface = load_chain(case)
        checks["input_hashes"].update(surface.hashes)
        result = heston_control(surface)
        checks["K1"][case.label] = result
        print("K1", case.label, result, flush=True)
    write(HERE / "checks.json", checks)
    if not all(row["passed"] for row in checks["K1"].values()):
        raise RuntimeError("K1 failed. Stop before fitting.")
    checks["K2"] = expansion_control()
    write(HERE / "checks.json", checks)
    print("K2", checks["K2"]["max_gap_bpF"], "bp of forward", flush=True)
    if not checks["K2"]["passed"]:
        raise RuntimeError("K2 failed. Stop before fitting.")
    return checks



def pde_score(surface: Surface, params: LogSvParams) -> Record:
    """Price on the archived final grid, using the IJTAF chain adapter."""
    start = perf_counter()
    prices = pde_calibration.price_chain_with_pde(
        chain=surface.chain,
        params=params,
        grid=GRID,
    )
    result = score(surface, invert(surface.chain, prices))
    result.update(
        prices=prices,
        grid=asdict(GRID),
        seconds=perf_counter() - start,
    )
    return result


def pde_control(label: str) -> Record:
    surface = load_chain(CASES[label])
    archive = surface.old_logsv
    reference_pp = archive["final"]["rmse_pp"]
    result = pde_score(surface, LogSvParams(**archive["parameters"]))
    error = abs(result["rmse_pp"] - reference_pp)
    delta = flat(result["ivols"]) - flat(archive["final"]["ivols"])
    print(f"K3 {label} {result['rmse_pp']:.8f} pp, error {error:.3g}", flush=True)
    return {
        "reference_pp": reference_pp,
        "rmse_pp": result["rmse_pp"],
        "error_pp": error,
        "max_iv_error_pp": 100 * np.max(abs(delta)),
        "passed": bool(error <= 1e-4),
    }


def validated_checks() -> Record:
    checks = read(HERE / "checks.json")
    if checks["environment"] != environment() or checks["benchmark_sha256"] != digest(BENCHMARK):
        raise ValueError("Repeat the controls with the current environment and benchmark")
    for relative, expected in checks["input_hashes"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Archived input changed since controls: {relative}")
    if not checks["K2"]["passed"] or not all(checks["K1"][k]["passed"] for k in CASES):
        raise RuntimeError("K1 and K2 must pass before any fit")
    return checks


def check_archives(checks: Record, workers: int) -> None:
    with ProcessPoolExecutor(max_workers=min(workers, len(CASES))) as pool:
        checks["K3"] = dict(zip(CASES, pool.map(pde_control, CASES), strict=True))
    write(HERE / "checks.json", checks)
    if not all(row["passed"] for row in checks["K3"].values()):
        raise RuntimeError("K3 failed. Inspect the archived PDE regression.")


FIELDS = {
    "LogSV": ("sigma0", "theta", "beta", "volvol"),
    "Heston": ("v0", "theta", "rho", "volvol"),
}
BOUNDS = {
    "LogSV": (np.array([.025, .025, -3., .2]), np.array([.8, 1., 3., 3.])),
    "Heston": (np.array([.0004, .0004, -.98, .03]), np.array([.5, 1., .8, 5.])),
}
SOLVER = {
    "max_nfev": 65,
    "ftol": 2e-6,
    "xtol": 2e-6,
    "gtol": 2e-5,
    "diff_step": 5e-4,
    "x_scale": "jac",
}


def start_vectors(surface: Surface, model: str) -> dict[str, np.ndarray]:
    atm = surface.chain.get_chain_atm_vols()
    s0, theta = float(atm[0]), float(atm[-1])
    if model == "Heston":
        starts = [[s0**2, theta**2, -.6, .7], [s0**2, 1.5 * theta**2, -.3, 1.5]]
        original = np.array([run["start"] for run in surface.old_heston["runs"]])
        np.testing.assert_allclose(
            starts, original[:, [0, 1, 3, 4]],
            rtol=0,
            atol=1e-12,
        )
    else:
        starts = [
            [s0, theta, surface.hist["beta"], surface.hist["epsilon"]],
            [s0, 1.4 * theta, .6 * surface.case.beta_start, 1.5],
        ]
    return {key: np.clip(x, *BOUNDS[model]) for key, x in zip(("A", "B"), starts)}


def parameters(surface: Surface, model: str, x: np.ndarray) -> LogSvParams | HestonParams:
    values = dict(zip(FIELDS[model], x, strict=True))
    if model == "Heston":
        return HestonParams(kappa=surface.hist["kappa"], **values)
    return LogSvParams(
        kappa1=surface.hist["kappa1"],
        kappa2=surface.hist["kappa2"],
        **values,
    )


def active_bounds(model: str, x: np.ndarray) -> list[str]:
    low, high = BOUNDS[model]
    distance = np.minimum(x - low, high - x) / (high - low)
    return [k for k, d in zip(FIELDS[model], distance) if d < 1e-4]


REFINEMENT = {
    **SOLVER,
    "max_nfev": 45,
    "ftol": 4e-6,
    "xtol": 4e-6,
    "gtol": 4e-5,
}


def optimize(
    label: str,
    model: str,
    start_id: str,
    winner: np.ndarray | None = None,
) -> Record:
    """One original least-squares budget on a fixed chain and fixed quadrature."""
    surface = load_chain(CASES[label])
    chain = surface.chain
    settings = fourier_settings(chain) if model == "LogSV" else {"order": 48, "cutoff": 800.}
    start = start_vectors(surface, model)[start_id] if winner is None else winner
    solver = SOLVER if winner is None else REFINEMENT
    scale = 100 * np.sqrt(surface.weights)
    calls = invalid = 0
    last_error = None

    # LogSVPricer.calibrate_model_params_to_chain with LogsvModelCalibrationType.PARAMS4
    # fits the same four parameters. Its vega or unit quote weights and SLSQP differ
    # from objective (7.1) and the least-squares optimizer shared with Heston here.
    def residual(x: np.ndarray) -> np.ndarray:
        nonlocal calls, invalid, last_error
        calls += 1
        try:
            params = parameters(surface, model, x)
            if model == "Heston":
                prices = engine.prices(
                    chain=chain,
                    params=params,
                    **settings,
                )
                if not np.isfinite(flat(prices)).all() or np.any(flat(prices) < -1e-12):
                    raise ValueError("Invalid premium")
                iv = invert(chain, [np.maximum(a, 1e-12) for a in prices])
            else:
                iv = expansion(chain, params, settings)
            if iv.shape != surface.mid.shape or not np.isfinite(iv).all() or np.any(iv <= 0):
                raise ValueError("Invalid implied volatility")
            return scale * (iv - surface.mid)
        except (ValueError, FloatingPointError, OverflowError) as exc:
            invalid += 1
            last_error = str(exc)
            return np.full(surface.mid.size, 1000.)

    residual(start)
    calls = invalid = 0
    last_error = None
    print(f"Fitting {label} {model} {start_id} with {settings}", flush=True)
    t0 = perf_counter()
    opt = least_squares(
        fun=residual,
        x0=start,
        bounds=BOUNDS[model],
        **solver,
    )
    elapsed = perf_counter() - t0
    rmse = float(np.linalg.norm(opt.fun))
    valid = not np.all(opt.fun == 1000.)
    print(f"{label} {model} {start_id} {rmse:.7f} pp, {elapsed:.2f}s, {opt.nfev} steps, "
          f"{invalid} invalid, x={opt.x}", flush=True)
    return {
        "id": start_id,
        "start": start,
        "x": opt.x,
        "parameters": october.pdict(parameters(surface, model, opt.x)),
        "active_bounds": active_bounds(model, opt.x),
        "status": opt.status,
        "success": bool(opt.success and valid),
        "valid": bool(valid),
        "message": opt.message,
        "optimality": opt.optimality,
        "nfev": opt.nfev,
        "njev": opt.njev,
        "calls": calls,
        "invalid_calls": invalid,
        "last_error": last_error,
        "seconds": elapsed,
        "rmse_pp": rmse if valid else None,
        "settings": settings,
    }


def compare_starts(model: str, runs: list[Record], best: Record) -> Record:
    if not all(r["valid"] for r in runs):
        return {"passed": False, "reason": "Invalid final evaluation"}
    difference = abs(runs[0]["x"] - runs[1]["x"])
    rel = difference / np.maximum(abs(best["x"]), np.finfo(float).eps)
    gap = abs(runs[0]["rmse_pp"] - runs[1]["rmse_pp"])
    return {
        "rmse_difference_pp": gap,
        "absolute_relative_difference_to_winner": dict(zip(FIELDS[model], rel)),
        "passed": bool(gap <= .002 and np.max(rel) <= .01),
    }


def validate_heston(surface: Surface, params: HestonParams) -> Record:
    chain = surface.chain
    initial = engine.prices(
        chain=chain,
        params=params,
        order=48,
    )
    refined = engine.prices(
        chain=chain,
        params=params,
        order=96,
        cutoff=1600.,
    )
    reference = heston_reference(
        c=chain,
        p=params,
    )
    iv = invert(chain, reference)
    result = score(surface, iv)
    result.update(
        prices=reference,
        max_gap_refined_bpF=1e4 * np.max(abs(flat(reference) - flat(refined))),
        max_gap_fit_bpF=1e4 * np.max(abs(flat(reference) - flat(initial))),
        max_gap_fit_pp=100 * np.max(abs(iv - invert(chain, initial))),
    )
    return result


def validate_logsv(
    surface: Surface,
    params: LogSvParams,
    settings: Record,
) -> tuple[Record, Record]:
    """Re-evaluate the winner and reprice exactly once on the archived fine PDE grid."""
    result = score(surface, expansion(surface.chain, params, settings))
    pde = pde_score(surface, params)
    maxima, exceptions = [], []
    for frame, fitted, check in zip(surface.groups, result["ivols"], pde["ivols"], strict=True):
        gap = 100 * (fitted - check)
        maxima.append(float(np.max(abs(gap))))
        for i in np.flatnonzero(abs(gap) > .05):
            quote = frame.iloc[i]
            exceptions.append({
                "expiry": quote.mat_id,
                "strike": quote.strike,
                "optiontype": quote.optiontype,
                "signed_gap_pp": gap[i],
            })
    pde.update(
        per_slice_max_abs_gap_pp=maxima,
        max_abs_gap_pp=max(maxima),
        above_005_pp=exceptions,
    )
    return result, pde


def fit_path(case: Case, model: str) -> Path:
    return HERE / f"{case.stem}_{model.lower()}_fit.json"


def finish(label: str, model: str, runs: list[Record], workers: int) -> None:
    surface = load_chain(CASES[label])
    path = fit_path(surface.case, model)
    report = {
        "snapshot": label,
        "date": surface.case.date,
        "model": model,
        "environment": environment(),
        "input_hashes": surface.hashes,
        "physical": surface.hist,
        "expiry_ids": list(surface.chain.ids),
        "days": surface.chain.ttms * 365,
        "quote_counts": [len(g) for g in surface.groups],
        "parameter_order": FIELDS[model],
        "bounds": BOUNDS[model],
        "solver": SOLVER,
        "objective": "IV RMSE in pp, equal expiry weights and equal shares within expiry",
        "max_workers": workers,
        "runs": runs,
        "runtime_seconds": sum(run["seconds"] for run in runs),
        "status": "awaiting validation",
    }
    write(path, report)
    valid = [r for r in runs if r["valid"]]
    if not valid:
        raise RuntimeError(f"{label} {model} has no valid optimum. See {path.name}.")
    best = min(valid, key=lambda r: r["rmse_pp"])
    report["winning_start"] = best["id"]
    report["K4"] = compare_starts(model, runs, best)
    if model == "LogSV":
        # Preserve the October final budget from the better of A/B. The expansion
        # uses one fixed Fourier grid throughout, including this continuation.
        final_run = optimize(label, model, "refinement", best["x"])
        report["refinement_solver"] = REFINEMENT
        report["refinement"] = final_run
        report["runtime_seconds"] += final_run["seconds"]
        write(path, report)
        if not final_run["valid"] or final_run["rmse_pp"] > best["rmse_pp"] + 1e-10:
            raise RuntimeError(f"{label} invalid LogSV continuation")
        best = final_run
    params = parameters(surface, model, best["x"])
    report["parameters"] = best["parameters"]
    report["active_bounds"] = best["active_bounds"]
    if model == "Heston":
        report["pricer"] = "Heston transform, independent characteristic-function rescore"
        report["final"] = validate_heston(surface, params)
    else:
        report["pricer"] = "SECOND, MMA, flat backbone, fixed uniform Fourier grid"
        report["final"], report["pde"] = validate_logsv(surface, params, best["settings"])
        np.testing.assert_allclose(report["final"]["rmse_pp"], best["rmse_pp"], atol=1e-10)
    success = all(r["success"] for r in runs) and best["success"]
    report["status"] = "completed" if success else "check convergence"
    write(path, report)
    print(
        f"{label} {model} winner {report['winning_start']}, K4={report['K4']['passed']}",
        flush=True,
    )


def fit_cases(labels: list[str], models: list[str], workers: int) -> None:
    tasks = [(label, model) for model in models for label in labels]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(optimize, *task, key): task
            for task in tasks for key in ("A", "B")
        }
        completed = {task: [] for task in tasks}
        for job in as_completed(pending):
            label, model = pending[job]
            runs = completed[label, model]
            runs.append(job.result())
            if len(runs) == 1:
                write(fit_path(CASES[label], model), {
                    "snapshot": label,
                    "model": model,
                    "status": "waiting for second start",
                    "runs": runs,
                })
            else:
                runs.sort(key=lambda row: row["id"])
                finish(label, model, runs, workers)


def _cli_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", choices=list(CASES))
    parser.add_argument("--model", choices=list(FIELDS))
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--stage",
        choices=("all", "checks", "k3", "fit"),
        default="all",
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
            model=None,
            workers=1,
            stage='all',
        )
    if args.workers < 1:
        _cli_parser().error("workers must be positive")
    checks = controls() if args.stage in ("all", "checks") else validated_checks()
    if args.stage in ("all", "checks", "k3"):
        check_archives(checks, args.workers)
    if args.stage in ("all", "fit"):
        if not all(checks["K3"][key]["passed"] for key in CASES):
            raise RuntimeError("Run and inspect the archived PDE checks first.")
        fit_cases(
            labels=[args.snapshot] if args.snapshot else list(CASES),
            models=[args.model] if args.model else ["Heston", "LogSV"],
            workers=args.workers,
        )


if __name__ == '__main__':
    run_local(local=Locals.FITS)
