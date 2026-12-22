"""Refit Heston without the Feller restriction on the 38 own-speed surfaces.

Run this module from the repository root. A is the vega-weighted IV RMSE in
volatility points. The cost is A with Feller minus A without, and the usage
ratio is nu**2/(2*kappa*theta). Historical speeds, quote sets and other models
come from the archived panel. This study only writes its local results.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from ..calibration_grid_report_20261219 import make_exhibits as exhibits
from ..own_speed_exhibits_20261220.revalidate import BASE, core, design, free_fit, study

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
REFERENCES = HERE.parent / "own_speed_exhibits_20261220" / "references"
PANEL = BASE / "fits.json"
FITS = HERE / "fits"
TABLES = HERE / "tables"
RECORD = HERE / "run_record.json"
SCRIPT = Path(__file__).resolve()
K1_TOL = 1e-6


def hashes(paths: list[Path], root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): core.digest(p) for p in sorted(set(paths))}


def inputs() -> tuple[dict, dict, dict]:
    """Pin the quote panel, calibration inputs, implementation and seven controls."""
    manifest = BASE / "run_record.json"
    source = core.read(manifest)
    panel_hash = core.digest(PANEL)
    core.require(panel_hash == source["outputs_sha256_relative_to_here"]["fits.json"], PANEL)
    data = core.read(PANEL)
    core.require(data["solver"] == core.SOLVER and data["tolerance_pp"] == design.TOL, "Policy")
    fits = data["fits"]
    keys = {k for k in fits if k.endswith("/Heston")}
    core.require(len(keys) == 38 and len(fits) == 266, "Unexpected panel")
    for key in keys:
        r = fits[key]
        core.require(r["market"] + "/Heston" == key and r["impose_feller"], key)
        core.require(r["status"] == "validated" and r["own_speed"] == r["physical"]["kappa"], key)
    paths = [PANEL, manifest, design.OLD, design.HERE / "quotes.csv", design.HERE / "design.json"]
    references = {}
    for path in sorted(REFERENCES.glob("*_Heston.json")):
        ref = core.read(path)
        key = ref["fit"]["market"] + "/Heston"
        core.require(ref["inputs"] == panel_hash and key in keys and key not in references, key)
        references[key] = ref["fit"]
        paths.append(path)
    core.require(len(references) == 7, "Expected seven stored references")
    paths += [
        HERE.parent / name
        for name in (
            "own_speed_exhibits_20261220/revalidate.py",
            "own_speed_exhibits_20261220/results.py",
            "calibration_grid_report_20261219/reprice.py",
            "calibration_grid_report_20261219/make_exhibits.py",
            "spx_risklab_exhibits_20261219/exhibits.py",
            "calibration_panel_20261217/design.py",
            "calibration_panel_20261217/study.py",
            "one_factor_sv/study.py",
            "one_factor_sv/validation.py",
        )
    ]
    paths += [
        REPO / "src/stochvolmodels" / name
        for name in (
            "models/heston/params.py",
            "models/heston/factor.py",
            "models/one_factor.py",
            "pricers/chebyshev_pricer.py",
            "pricers/one_factor_sv.py",
            "tests/_chebyshev_references.py",
            "data/option_chain.py",
        )
    ]
    fingerprints = hashes(paths, REPO)
    archived = source["inputs_sha256_relative_to_repository"]
    for path, digest in fingerprints.items():
        if path in archived:
            core.require(archived[path] == digest, f"Archived input changed: {path}")
    return fits, references, fingerprints


def destination(key: str) -> Path:
    return FITS / (key.replace("/", "_") + ".json")


def calibrate(key: str, record: dict) -> tuple[dict, float]:
    """Apply the same two-start fit and the full pricing checks to a single surface."""
    start = perf_counter()
    result = free_fit(key, record)
    core.require(all(result[k] == record[k] for k in ("degree", "width", "order")), key)
    return result, perf_counter() - start


def run_fits(fits: dict, refs: dict, meta: dict, workers: int, resume: bool) -> dict:
    keys = [k for k in fits if k.endswith("/Heston")]
    # Start expensive cases and the original comparison set early.
    keys.sort(key=lambda k: (k not in refs, -fits[k]["optimizer_s"]))
    pending = []
    free = {}
    for key in keys:
        path = destination(key)
        if resume and path.exists():
            core.require(core.digest(path) == meta["fit_sha256"][key], path)
            free[key] = core.read(path)["fit"]
        else:
            pending.append(key)
    session = dict(
        start_utc=datetime.now(timezone.utc).isoformat(),
        workers=workers,
        submitted=len(pending),
        errors={},
        seconds=0.0,
    )
    meta["sessions"].append(session)
    design.write_json(RECORD, meta)
    start = perf_counter()
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = {pool.submit(calibrate, k, fits[k]): k for k in pending}
            for future in as_completed(tasks):
                key = tasks[future]
                try:
                    fit, elapsed = future.result()
                    path = destination(key)
                    design.write_json(
                        path, dict(inputs=core.digest(PANEL), fit=fit, elapsed_s=elapsed)
                    )
                    meta["fit_sha256"][key] = core.digest(path)
                    free[key] = core.read(path)["fit"]
                    print(
                        f"{len(free):2d}/38 {key}  A={fit['rmse_pp']:.8f}  "
                        f"{elapsed:.1f}s  {fit['active_limits']}",
                        flush=True,
                    )
                except Exception as exc:
                    session["errors"][key] = repr(exc)
                    print(f"Failed {key}: {exc!r}", flush=True)
                session["seconds"] = perf_counter() - start
                design.write_json(RECORD, meta)
    session["seconds"] = perf_counter() - start
    design.write_json(RECORD, meta)
    core.require(not session["errors"] and len(free) == 38, session["errors"])
    return {k: free[k] for k in fits if k in free}


def check_references(free: dict, refs: dict) -> list[dict]:
    checks = []
    for key, old in refs.items():
        new = free[key]
        params = old["parameters"]
        core.require(set(params) == set(new["parameters"]), key)
        delta = abs(new["rmse_pp"] - old["rmse_pp"])
        relative = {}
        for name, value in params.items():
            actual = new["parameters"][name]
            if value == 0:
                core.require(actual == 0, (key, name, actual))
                relative[name] = 0.0
            else:
                relative[name] = abs(actual - value) / abs(value)
        checks.append(
            dict(
                key=key,
                abs_A=delta,
                relative=relative,
                passed=max(delta, *relative.values()) <= K1_TOL,
            )
        )
    return checks


def comparisons(fits: dict, free: dict) -> list[dict]:
    rows = []
    labels = {**exhibits.LIMIT_NAMES, ("volvol.upper", "box"): "vol-of-vol cap"}
    for key, r in free.items():
        market = r["market"]
        constrained = fits[key]
        params = r["parameters"]
        ratio = params["volvol"] ** 2 / (2 * params["kappa"] * params["theta"])
        np.testing.assert_allclose(ratio, r["feller_usage"], rtol=1e-12, atol=0)
        limits = r["active_limits"] or {}
        names = [labels.get((k, v), k.replace(".", " ")) for k, v in limits.items()]
        rows.append(
            dict(
                market=market,
                date=r["date"],
                with_feller=constrained["rmse_pp"],
                without=r["rmse_pp"],
                cost=constrained["rmse_pp"] - r["rmse_pp"],
                ratio=ratio,
                quadratic=fits[market + "/Quadratic"]["rmse_pp"],
                limits=names,
                active=limits,
            )
        )
    return rows


def panel_row(rows: list[dict]) -> tuple[str, str]:
    """Replace Heston in the original seven columns before applying panel_summary."""
    frame = exhibits.load_fits(BASE)
    before = exhibits.panel_summary(frame).splitlines()
    by_market = {r["market"]: r for r in rows}
    for idx in frame.index[frame.model == "Heston"]:
        row = by_market[frame.at[idx, "market"]]
        frame.at[idx, "A"] = row["without"]
        frame.at[idx, "limits"] = row["limits"]
    after = exhibits.panel_summary(frame).splitlines()
    (line,) = (s for s in after if s.startswith("Heston &"))
    changed = []
    for old, new in zip(before, after, strict=True):
        if old == new or new == line:
            continue
        name, _, _, seven, six, *_ = new.split(" & ")
        old_seven, old_six = old.split(" & ")[3:5]
        if six == "---":
            changed.append(f"{name} from {old_seven} to {seven} among seven")
        else:
            changed.append(f"{name} from {old_seven}/{old_six} to {seven}/{six}")
    return line.replace("Heston &", "Heston without Feller &", 1), ", ".join(changed)


def report(fits: dict, free: dict, checks: list[dict]) -> dict:
    rows = comparisons(fits, free)
    line, changed = panel_row(rows)
    mean_with = np.mean([r["with_feller"] for r in rows])
    mean_free = np.mean([r["without"] for r in rows])
    mean_quad = np.mean([r["quadratic"] for r in rows])
    costs = [r["cost"] for r in rows]
    spx = next(r for r in rows if r["market"] == "SPXW")
    share = spx["cost"] / (spx["with_feller"] - spx["quadratic"])
    below = sum(r["quadratic"] < r["without"] for r in rows)
    violations = sum(r["ratio"] > 1 for r in rows)
    macros = dict(
        fellerRefSurfaces=len(rows),
        fellerCostMin=f"{min(costs):z.3f}",
        fellerCostMax=f"{max(costs):.3f}",
        logsvBelowHestonFree=below,
        spxFellerShare=f"{100 * share:.0f}",
        fellerCostMedian=f"{median(costs):.3f}",
        hestonFreeFellerViolations=violations,
    )
    (TABLES / "panel_row.tex").write_text(line + "\n", encoding="utf-8")
    definitions = [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
    (TABLES / "macros.tex").write_text("\n".join(definitions) + "\n", encoding="utf-8")
    k1 = sum(c["passed"] for c in checks)
    max_a = max(c["abs_A"] for c in checks)
    max_param = max(max(c["relative"].values()) for c in checks)
    worst_grid = max(free.values(), key=lambda r: r["grid_gap_pp"])
    worst_ref = max(free.values(), key=lambda r: r["reference_gap_pp"])
    active = [r for r in rows if r["limits"]]
    binding = sum("feller_usage.upper" in (fits[k]["active_limits"] or {}) for k in free)
    text = [
        "# Heston with and without the Feller condition on 38 surfaces",
        "",
        "The cost is the increase in vega-weighted implied-volatility RMSE ($A$, in volatility "
        "points) when the Feller condition is imposed. Each comparison uses the same quotes, "
        "maturity weights, two starting rules, bounds and historical Heston speed. "
        "The fitted errors are in sample.",
        "",
        f"Removing the condition reduces Heston’s mean $A$ from {mean_with:.3f} to "
        f"{mean_free:.3f} points. Quadratic LogSV averages {mean_quad:.3f} points.",
        "",
        f"The condition binds on {binding} constrained fits. The minimum, median and maximum "
        f"increases are {min(costs):.6g}, {median(costs):.6f} and {max(costs):.6f} points. "
        f"Quadratic LogSV has lower $A$ than Heston without Feller on {below} of 38 surfaces. "
        f"The unconstrained ratio $\\nu^2/(2\\kappa\\theta)$ exceeds one on {violations} of 38.",
        "",
        f"On SPXW the Feller cost accounts for {100 * share:.2f}% of the gap between constrained "
        f"Heston and quadratic LogSV. The share is "
        f"({spx['with_feller']:.6f} − {spx['without']:.6f}) / "
        f"({spx['with_feller']:.6f} − {spx['quadratic']:.6f}). All calculations precede rounding.",
        "",
        "## Panel row",
        "",
        "Heston without Feller replaces constrained Heston for both rankings. The six-model "
        "ranking excludes signed Gaussian volatility.",
        "",
        "| Specification | Mean A | Median A | First of seven | First of six | "
        "Interior | Limits (fits) |",
        "|---|---:|---:|---:|---:|---:|---|",
        "| " + line.removesuffix(r"\\").replace(" & ", " | ") + " |",
        "",
        "The replacement also changes first-place counts in the other rows "
        f"(seven/six). The changes are {changed}.",
        "",
        "## Checks",
        "",
        f"**K1.** {k1} of 7 new fits reproduce the stored references. Maximum absolute error "
        f"in $A$ is {max_a:.6g} points. Maximum relative parameter error is {max_param:.6g}. "
        "Both tolerances are $10^{-6}$.",
        "",
        f"**K2.** All {len(free)} fits passed the assertions in `free_fit`. The largest absolute "
        f"IV gap to the finer grid is {worst_grid['grid_gap_pp']:.9g} points "
        f"({worst_grid['market']}). The largest gap to the independent analytical reference "
        f"is {worst_ref['reference_gap_pp']:.9g} points ({worst_ref['market']}). "
        f"The tolerance is {design.TOL:g} points.",
        "",
        f"**K3.** {len(active)} unconstrained fits have active limits.",
        "",
    ]
    for r in active:
        fit = free[r["market"] + "/Heston"]
        case = r["market"] if r["date"] in r["market"] else f"{r['market']} ({r['date']})"
        for name, label in zip(r["active"], r["limits"], strict=True):
            field = name.split(".")[0]
            text.append(f"- {case} reached the {label} ({field} = {fit['parameters'][field]:g}).")
    tiny = [r for r in rows if abs(r["cost"]) <= K1_TOL]
    if tiny:
        text += [
            "",
            "The Feller condition was slack on the following surfaces. The signed "
            "differences lie within the $10^{-6}$ point comparison tolerance.",
            "",
        ]
        text.extend(f"- {r['market']} gave {r['cost']:+.6g} points." for r in tiny)
    text += [
        "",
        "## Surface comparisons",
        "",
        "| Market | Date | A with Feller | A without Feller | Increase | "
        "ν²/(2κθ) without Feller | A quadratic LogSV |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        text.append(
            f"| {r['market']} | {r['date']} | {r['with_feller']:.6f} | "
            f"{r['without']:.6f} | {r['cost']:.8g} | {r['ratio']:.6f} | "
            f"{r['quadratic']:.6f} |"
        )
    (HERE / "REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return dict(
        panel_row=line,
        macros=macros,
        min_cost=min(costs),
        median_cost=median(costs),
        max_cost=max(costs),
        spx_share=share,
        K1=checks,
        K2_count=len(free),
        max_grid_gap_pp=worst_grid["grid_gap_pp"],
        max_reference_gap_pp=worst_ref["reference_gap_pp"],
        K3={r["market"]: r["active"] for r in active},
    )


def main(workers: int, resume: bool, report_only: bool) -> None:
    if not __debug__:
        raise RuntimeError("Enable assertions for free_fit.")
    start = perf_counter()
    environment = study.environment()
    core.require(set(environment["threads"].values()) == {"1"}, "Set thread counts to one")
    environment["additional_packages"] = {
        p: version(p) for p in ("numba", "llvmlite", "vanilla-option-pricers", "matplotlib")
    }
    fits, refs, fingerprints = inputs()
    run = dict(
        environment=environment,
        inputs_sha256_relative_to_repository=fingerprints,
        script_sha256=core.digest(SCRIPT),
        solver=core.SOLVER,
        tolerance_pp=design.TOL,
        fit_sha256={},
        sessions=[],
    )
    if resume or report_only:
        saved = core.read(RECORD)
        for k in ("environment", "inputs_sha256_relative_to_repository"):
            core.require(saved[k] == run[k], f"Resume mismatch: {k}")
        if report_only:
            saved.setdefault("calibration_script_sha256", saved["script_sha256"])
            saved.setdefault("calibration_finished_utc", saved["finished_utc"])
            saved["script_sha256"] = run["script_sha256"]
        else:
            core.require(saved["script_sha256"] == run["script_sha256"], "Changed script")
        run = saved
    elif RECORD.exists():
        raise FileExistsError("Use --resume to reuse verified study checkpoints.")
    FITS.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    if report_only:
        free = {}
        for key in fits:
            if key.endswith("/Heston"):
                path = destination(key)
                core.require(core.digest(path) == run["fit_sha256"][key], path)
                free[key] = core.read(path)["fit"]
    else:
        free = run_fits(fits, refs, run, workers, resume)
    checks = check_references(free, refs)
    run["summary"] = report(fits, free, checks)
    core.require(
        inputs()[2] == fingerprints and core.digest(SCRIPT) == run["script_sha256"],
        "Source changed during run",
    )
    outputs = [destination(k) for k in free] + [
        HERE / "REPORT.md",
        TABLES / "panel_row.tex",
        TABLES / "macros.tex",
    ]
    run["outputs_sha256_relative_to_here"] = hashes(outputs, HERE)
    run["report_only_seconds" if report_only else "seconds"] = perf_counter() - start
    run["fit_seconds"] = sum(s["seconds"] for s in run["sessions"])
    run["finished_utc"] = datetime.now(timezone.utc).isoformat()
    design.write_json(RECORD, run)
    core.require(all(c["passed"] for c in checks), checks)
    print(run["summary"]["panel_row"], run["summary"]["macros"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--report-only", action="store_true", help="Rebuild from verified fits")
    main(**vars(parser.parse_args()))
