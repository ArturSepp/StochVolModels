"""Warm-up exhibits. Supply 'all' for simulation and exhibits, 'report' to reuse MC or 'verify' to audit."""

from __future__ import annotations

import argparse
from enum import Enum
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter


import pandas as pd

from . import diagnostics as diag, simulation as sim, tables
from .tables import BASE, HERE, OLD, check, free, read, save, write

RECORD = HERE / "run_record.json"
VALUES = HERE / "exhibit_values.json"
REPORT = HERE / "REPORT.md"
REPO = sim.REPO


class Locals(Enum):
    ALL = "all"
    REPORT = "report"
    VERIFY = "verify"


def inputs():
    """Capture the original generators, data, wrapper, and implementation used by the MC."""
    extra = [
        REPO / "pyproject.toml",
        *HERE.glob("*.py"),
        *(OLD / "monte_carlo").glob("*_2026121?.csv"),
    ]
    extra += [Path(m.__file__) for m in (sim.rv.panel, tables.compact.history)]
    extra += [p for p in (REPO / "src/stochvolmodels").rglob("*.py") if p.is_file()]
    signed = sim.inputs() | tables.inputs() | sim.hashes(extra)
    for f in [
        "run_record.json",
        "fits.json",
        "historical.csv",
        "historical_run.json",
        "calibration_run.json",
        "model_summary.csv",
        "REPORT.md",
        "heston_feller_cost.csv",
        "tables/filter_estimates.tex",
    ]:
        check(sim.relative(BASE / f) in signed, f)
    return signed


def outputs():
    return sim.hashes(
        p
        for p in HERE.rglob("*")
        if p.is_file() and p != RECORD and p.suffix not in {".py", ".pyc"}
    )


def digest(record):
    return sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def verify():
    rec = read(RECORD)
    check(rec.pop("payload_sha256") == digest(rec), "Manifest checksum")
    sim.run_local(sim.Locals.VERIFY)
    check(inputs() == rec["inputs"], "Input changed")
    check(outputs() == rec["outputs"], "Output changed")
    check(
        rec["scripts"] == {k: v for k, v in rec["inputs"].items() if k.endswith(".py")},
        "Script record",
    )
    print(
        "Verified",
        len(rec["inputs"]),
        "inputs and",
        len(rec["outputs"]),
        "outputs including all simulation files.",
    )
    return rec


def collect(result):
    values = diag.calculate(result)
    values["macros"] = {}
    for k, entry in result["new"]["macros"].items():
        group = entry["file"]
        previous = {
            "history_macros.tex": OLD / "tables/binding-constraints.csv",
            "heston_free_macros.tex": free.TABLES
            / ("panel_row.tex" if k == "hestonFreeMeanA" else "macros.tex"),
        }.get(group, OLD / "tables" / group)
        values["macros"][k] = dict(
            old=result["old"]["macros"][k]["value"],
            new=entry["value"],
            old_source=sim.relative(previous),
            new_source=sim.relative(HERE / "tables" / group),
        )
    values["unrestricted_mean_pp"] = {k: v["unrestricted_mean"] for k, v in result.items()}
    values["K2"] = result["old"]["K2"]
    values["K4"] = values["details"]["new"]["failures"]
    for item in [*values["macros"].values(), *values["text"].values()]:
        check(all((REPO / item[key]).is_file() for key in ["old_source", "new_source"]), item)
    return values


def short_file(path):
    p = REPO / path
    for key, root in [("E", OLD), ("P", tables.PRIOR), ("F", free.HERE), ("W", BASE), ("N", HERE)]:
        if p.is_relative_to(root):
            return key + "/" + p.relative_to(root).as_posix()
    raise ValueError(path)


def value_table(rows, macro=False):
    lines = [
        "| Item | Previous | Warm-up | Previous source | Warm-up source |",
        "|---|---:|---:|---|---|",
    ]
    for name, r in rows.items():
        label = "`\\" + name + "`" if macro else name
        old, new = r["old"], r["new"]
        if macro:
            old, new = f"`{old}`", f"`{new}`"
        if r["old"] != r["new"]:
            new = "**" + new + "**"
        lines.append(
            f"| {label} | {old} | {new} | `{short_file(r['old_source'])}` | `{short_file(r['new_source'])}` |"
        )
    return "\n".join(lines)


def report(values, mc, checked):
    k2 = values["K2"]
    differences = [k for k, v in {**k2["archived"], **k2["manuscript"]}.items() if not v]
    d = values["details"]["new"]
    prev = values["details"]["old"]
    results = values["K3"]
    m = d["selection"]["mc"]
    names = diag.NAMES
    repeats = pd.DataFrame(d["reruns"])
    peak = repeats.groupby("seed").max_abs_z.max()
    # Fail closed if an input revision invalidates this dated report's interpretation.
    check(
        len(d["agreements"]) == 38
        and d["outside"] == 92
        and len(d["failures"]) == 0
        and len(d["coarse"]) == 9
        and (repeats.groupby("seed").contracts.sum() == 583).all(),
        "Check MC narrative",
    )
    check(
        d["flags_by_asset"]["GARCH"]["BTC"] == 56
        and d["flags_by_asset"]["ThreeHalves"] == dict(SPX=0, GLD=7, TLT=4, BTC=25),
        "Check asset counts",
    )
    check(
        [f"{x:.3f}" for x in d["iv_range_pp"]] == ["0.070", "0.088"]
        and d["selection"]["chebyshev"]["first_six"]["Quadratic"] == 25
        and d["selection"]["chebyshev"]["quadratic_below_heston"] == 36,
        "Check winners",
    )
    check(
        [v["rmse_pp"] for v in d["ranks"].values()] == [1, 2, 1, 3]
        and d["smile"]["floor"]
        and all(v["outside_pp"] < 0 for v in d["smile"]["spx"]),
        "Check examples",
    )
    check(
        {k for k, v in d["smile"]["btc"].items() if v["trough_is_interior"]}
        == {"Gaussian", "Quotes", "Linear", "ExpOU", "GARCH"},
        "Check BTC curvature",
    )
    check(
        values["macros"]["histIndexBinds"]["new"] == "163"
        and values["macros"]["hestonFreeFellerViolations"]["new"] == "36",
        "Check bound counts",
    )
    changed = sum(r["new"] != r["old"] for r in values["macros"].values())
    lines = [
        "# Manuscript exhibits after 21 filter updates",
        "21 December 2026 · What Is a Robust Stochastic Volatility Model?",
        "The 38 surfaces give the same seven-model winner under Chebyshev and conditional Monte Carlo on every date. Quadratic LogSV has the smallest mean error under both methods. Signed Gaussian wins the most individual surfaces. Relaxing the Feller condition lowers Heston’s mean error to 0.5597 points, below the seven-model leader, and gives 36 violations of the condition.",
        "Use the [new fragments](tables/) and [smile figure](figures/example_smiles.png) with the existing [warm-up filter table](../warmup_21_20261221/tables/filter_estimates.tex). The manuscript, original runs and package are unchanged. No parameters were optimised. The 19 GARCH sensitivity fits and 38 unrestricted Heston controls stay outside the main ranking.",
        "## Changes to the prose",
        "**§5.4.** The seven IV-gap RMSEs now range from 0.070 to 0.088 volatility points. These are errors between pricing methods. The independent numerical pricing checks in the solver table use different references.",
        "**§7.4.** Quadratic LogSV still ranks first on SPXW and TLT, second on GLD and third on BTC. The TLT level is still at its 1% lower bound. Keep the SPXW wing statement. For BTC use “Of the three curves shown, signed Gaussian best captures the bend in the 11-day smile, though it understates the left-wing decline.”",
        f"**§7.5.** Of 18,655 price comparisons, 92 exceed three standard errors on the original grid. There are 56 for GARCH diffusion on BTC and 36 for 3/2, comprising 7 on GLD, 4 on TLT and 25 on BTC. With four times the steps, both seeds bring all 583 contracts on the nine affected surfaces within three standard errors. Across the six positive-state models quadratic LogSV wins 25 surfaces with Chebyshev and {m['first_six']['Quadratic']} with MC. It beats constrained Heston on 36 and {m['quadratic_below_heston']} surfaces respectively. Contracts share paths, so counts are descriptive.",
        "**Appendix D.** Keep the observation windows. The first 21 observations update the filter, and observation 22 contributes the first likelihood term. BTC uses daily observations and the other assets use trading sessions.",
        "\n".join(
            [
                "| Example | Data start | First scored | Last scored | Observed | Scored |",
                "|---|---|---|---:|---:|",
            ]
            + [
                f"| {a} | {v['start']} | {v['first_scored']} | {v['end']} | {v['n']:,} | {v['scored']:,} |"
                for a, v in d["examples"].items()
            ]
        ),
        "## Verification",
        f"**K1 passed.** Checked the warm-up manifest payload and {checked} files beneath its run directory, including the root manifest. The calibration and historical manifests authenticate all 266 individual histories. The comparison manifest links the existing filter fragment. Checksums were verified before use and rechecked at handback.",
        f"**K2.** Compared {len(k2['archived'])} archived files and {len(k2['manuscript'])} replacement blocks. "
        + (
            "Differences in " + ", ".join(differences) + "."
            if differences
            else "All match. No differing file."
        )
        + " The text comparisons normalise line endings. The PNG check compares file bytes and decoded pixels. The previous MC rows use the archived contract-level results. Only the warm-up panel was simulated. The file-by-file checks are in `exhibit_values.json`.",
        "**K3 passed.** The means and seven-model counts agree with the [warm-up report](../warmup_21_20261221/REPORT.md) and `model_summary.csv`. The six-model winners are recomputed from unrounded scores after excluding signed Gaussian and cross-checked with the MC summary’s Chebyshev column. The two right columns use MC repricing at fixed parameters.",
        "\n".join(
            [
                "| Model | Chebyshev mean | First of 7 | First of 6 | MC mean | MC first of 6 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            + [
                f"| {names[k]} | {row['mean']:.4f} | {row['seven']} | {row['six'] if row['six'] is not None else '—'} | {m['mean_A'][k]:.4f} | {m['first_six'].get(k, '—')} |"
                for k, row in results.items()
            ]
        ),
        f"The Feller condition binds in 36 constrained fits. The historical GARCH moment bound binds on 19 dates, down from 23. The unrestricted Heston mean changes from {values['unrestricted_mean_pp']['old']:.6f} to {values['unrestricted_mean_pp']['new']:.6f} points, printed as 0.560. All Heston control statistics use 38 surfaces. Only the original seven controls enter the legacy example checks.",
        "The historical index count is 163 of 266. The original `compact.py` does not recognise the new historical `L.upper` tag. On each of the nine SPX 3/2 histories the search level reaches 0.75. The adapter separates this coordinate after the original bytes pass the digest check. These nine hits enter neither the index mapping nor the GARCH moment count. See [historical counts](tables/historical_binds.csv) and [level ceilings](tables/historical_levels_at_cap.csv). The option-stage 3/2 cap is a separate statistic.",
        f"**K4.** {len(values['K4'])} price gaps above three standard errors remain. The largest absolute gaps are {peak.iloc[0]:.4f} SE and {peak.iloc[1]:.4f} SE. The table in the paper keeps the original grid. Price RMSE is below the root mean square standard error for all seven specifications.",
        "Conditional Monte Carlo uses 65,536 paths, 360 steps per year before refinement, refinement 3 and seed 20261218. Refinement 5 quadruples the steps. The two seeds cover the same contracts, expiries, delta screen and vega weights. Each model uses 2,665 contracts. The refinement repeats every contract for the affected specification on that surface.",
    ]
    for gap in values["K4"]:
        lines.append(
            f"- {gap['key']} · {gap['contract']} · seed {gap['seed']} · {gap['z']:+.5f} SE"
        )
    case = [
        "| Surface | Model | Initial gaps > 3 SE | Contracts per seed | Max abs. SE, 20261218 | Max abs. SE, 20261219 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for v in d["coarse"]:
        key = v["market"] + "/" + v["model"]
        pair = repeats[repeats.key == key].sort_values("seed")
        case.append(
            f"| {v['market']} | {names[v['model']]} | {v['outside']} | {pair.contracts.iloc[0]} | {pair.max_abs_z.iloc[0]:.4f} | {pair.max_abs_z.iloc[1]:.4f} |"
        )
    lines += [
        "\n".join(case),
        "## Smile checks",
        "![SPXW and BTC smiles](figures/example_smiles.png)",
        "Constrained Heston falls below the bid at both endpoints of both SPXW smiles. Gaps below are fitted IV minus quote, in volatility points.",
        "\n".join(
            ["| Days | Endpoint | K/F | Gap to mid | Gap to bid |", "|---:|---|---:|---:|---:|"]
            + [
                f"| {r['days']} | {r['wing']} | {r['k']:.4f} | {r['gap_pp']:.3f} | {r['outside_pp']:.3f} |"
                for r in d["smile"]["spx"]
            ]
        ),
        "At the 11-day BTC expiry, measure curvature by the height of the line between endpoint IVs above the smile at the quoted strike nearest the forward. The drop is the decline from the lowest strike to the first minimum. All three quantities after K/F are in volatility points. The expiry RMSE uses renormalised vega weights.",
        "\n".join(
            ["| Curve | K/F at low | Drop | Line minus smile | RMSE |", "|---|---:|---:|---:|---:|"]
            + [
                f"| {names.get(k, k)} | {v['trough_k']:.4f} | {v['left_drop_pp']:.3f} | {v['end_chord_gap_pp']:.3f} | {v['rmse_pp']:.3f} |"
                for k in ["Quotes", "Gaussian", "Quadratic", "Heston"]
                for v in [d["smile"]["btc"][k]]
            ]
        ),
        "Signed Gaussian alone among the plotted models has an interior minimum, at the same first minimum as the mid quotes. Its left-wing decline is only 0.063 points against 1.310 in the data. Exponential OU, linear LogSV and GARCH also have interior minima near the forward. Restrict the visual claim to the three displayed fits.",
        "## W3 · Values for the text",
        "Bold highlights changes. Source keys link to [E, previous exhibits](../own_speed_exhibits_20261220/), [F, previous Heston controls](../heston_free_panel_20261220/), [P, previous panel](../own_speed_panel_20261220/), [W, warm-up fits](../warmup_21_20261221/) and [N, new exhibits](./). [Machine-readable values](exhibit_values.json) give repository-relative paths and unrounded diagnostics.",
        value_table(values["text"]),
        "### Surface winners",
        "The old and new columns show winners under both methods. The direct comparison of the two pricers is within each panel.",
        "\n".join(
            [
                "| Surface | Previous Chebyshev | Previous MC | New Chebyshev | New MC |",
                "|---|---|---|---|---|",
            ]
            + [
                "| "
                + key
                + " | "
                + " | ".join(
                    names[rec["winners"][key][method]]
                    for rec in (prev, d)
                    for method in ("chebyshev", "mc")
                )
                + " |"
                for key in d["winners"]
            ]
        ),
        f"### Manuscript macros · {changed} of {len(values['macros'])} values change",
        value_table(values["macros"], True),
        "## Porting the fragments",
        "Use the three macro files under the corresponding source comments. The solver and examples fragments contain complete tabular environments. The panel summary ends at the dividing rule. Insert `heston_free_row.tex` next and keep the manuscript’s closing rule and tabular end. Replace only the four data rows in the parameter table and the seven data rows in the MC table. The compact option table includes its caption and label. Keep the historical filter table from the warm-up run.",
        "## Reproduction",
        f"Run from the checkout root with the archived data available. The original Monte Carlo pass used {mc['workers']} workers and took {mc['seconds']['main']:.1f} seconds, plus {mc['seconds']['refinement']:.1f} seconds for refinement. The [manifest](run_record.json) records timings, package versions, paths and SHA-256 digests. It covers its own payload by excluding only the checksum field.",
        r"""```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:NUMBA_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
$env:PYTHONIOENCODING = 'utf-8'
$py = 'C:\Python\StochVolModels312\Scripts\python.exe'
$module = 'papers.robust_volatility_models_2026.replication.warmup_exhibits_20261221.run'
& $py -B -m $module all --workers 10
& $py -B -m $module verify
```""",
        "The `all` command runs MC when no completed, verified record exists and supports restart from case files. Use `report` to regenerate exhibits from the completed MC run. Use `verify` for read-only verification against the snapshot, including the source manuscript. Subsequent manual edits to that manuscript change its digest.",
    ]
    save(REPORT, "\n\n".join(lines))


def run_local(local=Locals.ALL, workers=10):
    if local == Locals.VERIFY:
        return verify()
    check(__debug__ and local in (Locals.ALL, Locals.REPORT), "Run without -O")
    if local == Locals.ALL and not sim.STAMP.exists():
        sim.run_local(sim.Locals.MC, workers)
    started = sim.utc()
    start = perf_counter()
    mc = sim.run_local(sim.Locals.VERIFY)
    signed = inputs()
    stage = perf_counter()
    results = tables.build()
    split = perf_counter()
    values = collect(results)
    check(values["K2"]["pixels_equal"], "Archived figure mismatch")
    write(VALUES, values)
    checked = sum(k.startswith(sim.relative(BASE) + "/") for k in sim.warm_inputs())
    report(values, mc, checked)
    environment = sim.rv.study.environment()
    environment["packages"] = {
        name: version(name)
        for name in ["numpy", "pandas", "scipy", "matplotlib", "pillow", "numba", "llvmlite"]
    }
    environment.update(
        backend=tables.res.ex.plt.get_backend(), numba_threads=os.environ.get("NUMBA_NUM_THREADS")
    )
    check(signed == inputs(), "An input changed during production")
    record = dict(
        started_utc=mc["started_utc"],
        report_started_utc=started,
        workers=mc["workers"],
        simulation=mc["simulation"],
        fine=dict(refinement=sim.SIM.refinement + 2, seeds=diag.SEEDS),
        environment=environment,
        checks=dict(K1_files=checked, K2=values["K2"], K3=values["K3"], K4=values["K4"]),
        inputs=signed,
        scripts={k: v for k, v in signed.items() if k.endswith(".py")},
        outputs=outputs(),
    )
    record.update(
        completed_utc=sim.utc(),
        seconds=dict(
            mc=mc["seconds"],
            inputs=stage - start,
            exhibits_both_panels=split - stage,
            diagnostics_and_report=perf_counter() - split,
            production_total=mc["seconds"]["total"] + perf_counter() - start,
        ),
    )
    record["payload_sha256"] = digest(record)
    write(RECORD, record)
    return verify()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=[s.value for s in Locals])
    cli.add_argument("--workers", default=10, type=int)
    args = cli.parse_args()
    run_local(local=Locals(args.task), workers=args.workers)
