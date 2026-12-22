"""Check the two-start run, replay the selected solutions and write the four handoff files."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import run as u

HERE = Path(__file__).resolve().parent
EARLY = HERE.parent / "cross_asset_physical_pricing_20261124/quarterly_panel/date_results.csv"
KEYS = (
    "unrestrictedFits",
    "unrestrictedSpeedBound",
    "unrestrictedShortHalfLife",
    "unrestrictedMeanA",
)
check = u.check
read = u.core.read


def counts(k1, k2, theta):
    return (
        len(k1),
        int((k1 >= 29.9).sum()),
        int(((365 * math.log(2)) / (k1 + k2 * theta) < 15).sum()),
    )


def prior():
    df = pd.read_csv(EARLY)
    out = counts(df.kappa1_unrestricted, df.kappa2_unrestricted, df.theta_unrestricted)
    check(out == (47, 25, 39), "Unexpected earlier count")
    return (*out, f"{df.rmse_unrestricted.mean():.3f}")


def audit(data):
    r, z, replay, group = data
    u.validate(r, z)
    s = u.surface(r)
    x = np.array(z["x"])
    for i, k in enumerate(u.FIELDS):
        check(x[i] == z["parameters"][k], "Named parameters")
    check(z["winner"] == 1 + int(z["runs"][1]["rmse_pp"] < z["runs"][0]["rmse_pp"]), "Winner")
    check(z["converged"] == z["runs"][z["winner"] - 1]["success"], "Solver status")
    check(len(z["runs"]) == 2, "Start count")
    np.testing.assert_array_equal(z["fixed_x"], u.extend(r, r["x"]))
    check(z["fixed_rmse_pp"] == r["rmse_pp"], "Benchmark")
    check(
        z["speed_bound"] == (x[2] >= 29.9) and z["short_half_life"] == (z["half_life_days"] < 15),
        "Indicators",
    )
    check(z["speed"] == x[2] + x[1] * x[3] and z["m_C"] == x[3] - u.floor(x[4]), "Speed or surplus")
    check(z["m_C"] >= 0, "Martingale condition")
    check(
        all(r[k] == z[k] for k in ("asset", "market", "date", "degree", "order", "width")),
        "Pricing setup",
    )
    check(
        (r["degree"], r["order"], r["width"]) == (84 if r["asset"] == "BTC" else 80, 44, None),
        "Grid",
    )
    iv, _, width = u.price(s, r, x, shape=z["shape"])
    check(abs(width - z["width_used"]) < 1e-12, "Width")
    np.testing.assert_allclose(iv, z["iv"], rtol=0, atol=1e-11)
    ref = np.asarray(z["reference_iv"])
    q = s.selected
    w = (q.vega / (4 * q.groupby("ttm").vega.transform("sum"))).to_numpy()
    np.testing.assert_allclose(w, q.weight, rtol=0, atol=1e-14)
    for values, target in (
        (iv, z["rmse_pp"]),
        (ref, z["reference_rmse_pp"]),
        (r["iv"], r["rmse_pp"]),
    ):
        score = 100 * math.sqrt(w @ np.square(values - q.mid_iv.to_numpy()))
        check(abs(score - target) < 1e-9, "RMSE recomputation")
    j = int(np.argmax(abs(np.array(z["iv"]) - ref)))
    check(
        j == z["worst_index"] and str(q.contract.iloc[j]) == z["worst_contract"], "Worst contract"
    )
    check(max(replay.values()) <= u.TOL, "K1")
    gain = r["rmse_pp"] - z["rmse_pp"]
    check(abs(gain - z["improvement_pp"]) < 1e-12, "RMSE gain")
    row = {k: z[k] for k in ("market", "asset", "date", "quotes")}
    row.update(sample=group, **z["parameters"])
    row.update(
        {
            k: z[k]
            for k in (
                "m_C",
                "speed",
                "half_life_days",
                "speed_bound",
                "short_half_life",
                "fixed_rmse_pp",
                "rmse_pp",
                "improvement_pp",
                "winner",
                "converged",
                "shape",
                "degree",
                "order",
                "width_used",
                "reference_rmse_pp",
                "reference_gap_pp",
                "worst_contract",
                "worst_ttm",
                "worst_strike",
            )
        }
    )
    row.update(
        active_limits=" | ".join(z["active_limits"]),
        k2_ok=gain >= -u.TOL,
        k1_rmse_gap_pp=replay["rmse_gap_pp"],
        k1_max_iv_gap_pp=replay["max_iv_gap_pp"],
        historical_kappa1=z["fixed_x"][2],
        historical_kappa2=z["fixed_x"][3],
    )
    for i, start in enumerate(z["runs"], 1):
        for name in ("success", "nfev", "rmse_pp"):
            row[f"start{i}_{name}"] = start[name]
    return row, q.contract.astype(str).tolist()


def note(d, fits, old, macros, tolerance):
    a = d.fixed_rmse_pp
    b = d.rmse_pp
    peak = d.loc[d.reference_gap_pp.idxmax()]
    closest = d.loc[d.improvement_pp.idxmin()]
    flags = Counter(flag for z in fits.values() for flag in z["active_limits"])
    lower2 = d.active_limits.str.contains("kappa2.lower", regex=False)
    upper2 = d.active_limits.str.contains("kappa2.upper", regex=False)
    speed_hits = d.active_limits.str.contains("kappa", regex=False)
    nonconv = d[~d.converged]
    failed = d[~d.k2_ok]
    bad = d[d.reference_gap_pp > tolerance]
    issues = []
    for name, z in fits.items():
        for i, trial in enumerate(z["runs"], 1):
            if not trial["success"]:
                status = "selected" if i == z["winner"] else "discarded"
                issues.append(
                    f"- {name}, start {i} ({status}), {trial['nfev']} evaluations. {trial['message']}"
                )

    def status(n):
        return "PASS" if not n else "FAIL"

    def markets(frame):
        return ", ".join(frame.market) or "none"

    lines = [
        "# Quadratic LogSV with both mean-reversion coefficients free",
        "",
        f"Across the same 38 surfaces, freeing κ₁ and κ₂ changes mean vega-weighted RMSE from **{a.mean():.3f} to {b.mean():.3f} volatility points**. The mean paired reduction is {d.improvement_pp.mean():.4f} points ({100 * (1 - b.mean() / a.mean()):.1f}% of the original mean).",
        "",
        "## Counts for Section 7.3",
        "",
        "| Macro | Earlier run | Current panel | Definition |",
        "|---|---:|---:|---|",
    ]
    for name, v, desc in zip(
        KEYS,
        old,
        (
            "Surfaces",
            "κ₁ ≥ 29.9",
            "Half-life < 15 calendar days",
            "Mean surface RMSE, volatility points",
        ),
        strict=True,
    ):
        lines.append(f"| `\\{name}` | {v} | **{macros[name]}** | {desc} |")
    lines += [
        "",
        "Use **38 surfaces** in Section 7.3. The panel contains 32 quarterly observations and six single-date examples across SPX, GLD, TLT and BTC. The [earlier run](../cross_asset_physical_pricing_20261124/quarterly_panel/date_results.csv) included USO and ETH. Its mean is computed from `rmse_unrestricted` for context. Only the current four- and six-parameter fits are paired.",
        "",
        "## Matched comparison with Table 7",
        "",
        "Each surface has equal weight in the following summaries. The final two columns count six-parameter fits.",
        "",
        "| Sample | Fits | Four mean | Four median | Six mean | Six median | κ₁ ≥ 29.9 | Below 15 days |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, g in [
        ("All", d),
        ("Quarterly", d[d["sample"] == "panel"]),
        ("Single dates", d[d["sample"] != "panel"]),
    ] + [(a1, d[d.asset == a1]) for a1 in ("SPX", "GLD", "TLT", "BTC")]:
        lines.append(
            f"| {key} | {len(g)} | {g.fixed_rmse_pp.mean():.3f} | {g.fixed_rmse_pp.median():.3f} | {g.rmse_pp.mean():.3f} | {g.rmse_pp.median():.3f} | {g.speed_bound.sum()} | {g.short_half_life.sum()} |"
        )
    lines += [
        "",
        "## Mean reversion and active limits",
        "",
        "| Parameter | Minimum | Median | Maximum | At lower limit | At upper limit |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for col, label in (("kappa1", "κ₁"), ("kappa2", "κ₂")):
        lines.append(
            f"| {label} | {d[col].min():.8f} | {d[col].median():.8f} | {d[col].max():.8f} | {flags[col + '.lower']} | {flags[col + '.upper']} |"
        )
    lines += [
        "",
        f"The local speed at θ is κ₁ + κ₂θ per year. The half-life is 365 ln(2) divided by this speed. It ranges from {d.half_life_days.min():.2f} to {d.half_life_days.max():.2f} calendar days with median {d.half_life_days.median():.2f}.",
        "",
        f"At least one mean-reversion coefficient reaches a limit on **{speed_hits.sum()} of 38** surfaces. κ₂ reaches a limit on {(lower2 | upper2).sum()} surfaces. Of the {lower2.sum()} lower-limit cases, {(lower2 & (d.beta <= 0)).sum()} are at 0.0001 with β ≤ 0 and {(lower2 & (d.beta > 0)).sum()} are at β + 0.0001 with β > 0. The latter reflect the martingale constraint. These counts indicate sensitivity to the chosen limits. They do not by themselves establish weak identification.",
        "",
        f"A limit is active within 10⁻⁷ × max(1, absolute limit), consistent with the panel code. The wider 29.9 threshold adds {int(d.speed_bound.sum()) - flags['kappa1.upper']} observations beyond the active κ₁ ceiling. The κ₂ floor is max(β, 0) + 0.0001 for each solution. The minimum excess above it is {d.m_C.min():.6g}.",
        "",
        "| Active limit | Count | Markets |",
        "|---|---:|---|",
    ]
    for key in sorted(flags):
        names = [z["market"] for z in fits.values() if key in z["active_limits"]]
        lines.append(f"| `{key}` | {len(names)} | {', '.join(names)} |")
    lines += [
        "",
        f"{(d.active_limits == '').sum()} fits are interior. A fit can touch multiple limits. [Per-surface results](summary.csv) give all six parameters and both start scores.",
        "",
        "## Validation",
        "",
        f"- **K1 {status((d.k1_rmse_gap_pp > u.TOL).sum())}.** The stored four-parameter fits replay on all 38 surfaces. Maximum absolute RMSE difference {d.k1_rmse_gap_pp.max():.6g} points and maximum IV difference {d.k1_max_iv_gap_pp.max():.6g} points. Tolerance 0.000001.",
        f"- **K2 {status(len(failed))}.** {d.k2_ok.sum()}/38 six-parameter fits have RMSE at most the paired benchmark plus 0.000001 points. Smallest reduction {closest.improvement_pp:.8f} points on {closest.market}. Exceptions include {markets(failed)}."
        if len(failed)
        else f"- **K2 PASS.** 38/38 six-parameter fits have RMSE at most the paired benchmark plus 0.000001 points. Smallest reduction {closest.improvement_pp:.8f} points on {closest.market}.",
        "- **K3 PASS.** All 38 selected fits and all 76 endpoints satisfy their boxes and the β-dependent κ₂ floor. Active limits are listed above.",
        f"- **K4 {status(len(bad))}.** Independent Table 5 repricing covers all {d.quotes.sum():,} selected contracts. The largest absolute IV gap is **{peak.reference_gap_pp:.9g} volatility points** on {peak.market}, contract `{peak.worst_contract}`, strike {peak.worst_strike:g}, maturity {365 * peak.worst_ttm:.2f} days. {len(bad)} surfaces exceed the Table 5 tolerance of {tolerance:g} points.",
        "",
        f"Repricing the selected parameters with the independent solver gives a mean RMSE of {d.reference_rmse_pp.mean():.6f} points against {d.rmse_pp.mean():.6f} on the calibration grid. The largest absolute shift in surface RMSE is {(d.reference_rmse_pp - d.rmse_pp).abs().max():.8g} points.",
        "",
        f"The optimiser reported success for {76 - len(issues)}/76 starts and {38 - len(nonconv)}/38 selected solutions. The Chebyshev price shape checks passed for {d['shape'].sum()}/38. Independent prices passed the inversion and shape checks on all surfaces.",
    ]
    if len(nonconv):
        lines += [
            "",
            f"Selected solutions without a convergence flag include {markets(nonconv)}. The lower objective determines the selection even when a run reaches the evaluation cap.",
        ]
    if issues:
        lines += ["", "Solver exceptions", "", *issues]
    if len(bad):
        lines += ["", f"Check repricing on {markets(bad)} before adopting the counts."]
    if not d["shape"].all():
        lines += ["", f"Chebyshev shape exceptions on {markets(d[~d['shape']])}."]
    lines += [
        "",
        "## Reproduction",
        "",
        "The [benchmark](../direct_c/results/fits.json) provides the historical κ₁ and κ₂, two starts and solver settings. The original boxes are [0.025, 0.8] for σ₀ (upper limit 1.5 for BTC), [0.01, 1] for θ, [−3, 3] for β and [0.2, 5] for ε. The [design](../calibration_panel_20261217/design.json) identifies the 32 quarterly observations. The [quotes](../calibration_panel_20261217/quotes.csv) are filtered at absolute delta strictly above 0.05. Each of four expiries gets one quarter of the weight, allocated by vega within that expiry. The objective is 100 times the square root of the weighted mean squared IV error.",
        "",
        "Both starts use the stored historical speeds. The solver varies κ₁ over [0.05, 30] and searches a fraction in [0, 1] of the distance from the κ₂ floor to 30. The lower objective wins. The stored optimum is used only for the four-parameter replay. Chebyshev degrees are 80 for SPX, GLD and TLT and 84 for BTC, with order 44 and adaptive width 1.65 √(β² + ε²) clipped to [2.6, 4.5].",
        "",
        "The independent [finite-difference pricer](../one_factor_sv/validation.py) uses meshes of 900 × 144 and 1,800 × 288. Its inversion uses a Black control variate and 48 Gauss–Legendre nodes per interval on eight intervals. Richardson extrapolation combines prices as (4 × fine − coarse) / 3 before IV inversion.",
        "",
        "Run from the repository root with the local panel inputs. The calibration command reuses existing checkpoints only when input hashes match. The check replays the historical benchmark. The report reprices the winners on the calibration grid and checks all saved reference IVs.",
        "",
        "```powershell",
        "$env:PYTHONPATH = (Resolve-Path src).Path",
        "$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:NUMBA_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'",
        r"$py = 'C:\Python\StochVolModels312\Scripts\python.exe'",
        "$mod = 'papers.robust_volatility_models_2026.replication.unrestricted_quadratic_20261221'",
        '& $py -B -m "$mod.run" run --workers 14',
        '& $py -B -m "$mod.run" verify --workers 4',
        '& $py -B -m "$mod.report" --workers 4',
        "```",
        "",
        "[Full results](fits.json) contain both starts, selected parameters, contract identifiers and IVs in decimal units. [Macros](macros.tex) are supplied for manual transfer. Replace the three existing definitions and add the mean once.",
        "",
    ]
    return "\n".join(lines)


def generate(workers=4, partial=False):
    source, full = u.load()
    manifest = read(u.CACHE / "inputs.json")
    check(
        u.hashes() == manifest["hashes"] and source["solver"] == manifest["solver"], "Input change"
    )
    design = read(u.study.HERE / "design.json")
    earlier = prior()
    metrics = read(u.CACHE / "replay.json")
    check(metrics.keys() == full.keys(), "K1 keys")
    records = {k: r for k, r in full.items() if u.path(r).is_file()}
    check(partial or len(records) == 38, "Incomplete run")
    fits = {k: read(u.path(r)) for k, r in records.items()}
    tasks = [(r, fits[k], metrics[k], design[r["market"]]["sample"]) for k, r in records.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        output = list(pool.map(audit, tasks))
    for (key, z), (_, ids) in zip(fits.items(), output, strict=True):
        z.update(replay=metrics[key], contracts=ids, sample=design[z["market"]]["sample"])
    d = pd.DataFrame([row for row, _ in output])
    print(
        "Earlier",
        earlier,
        "verified",
        len(d),
        "quotes",
        sum(d.quotes),
        "K2 failures",
        sum(~d.k2_ok),
        "max gap",
        d.reference_gap_pp.max(),
        flush=True,
    )
    if partial:
        print("Progress check only. No files generated.")
        return
    check(d.asset.value_counts().to_dict() == {"SPX": 9, "GLD": 9, "TLT": 10, "BTC": 10}, "Assets")
    check(len(d.market.unique()) == 38 and d.quotes.sum() == 2665, "Wrong panel size")
    check(sum(d["sample"] == "panel") == 32 and sum(d["sample"] == "December") == 6, "Dates")
    check(
        (round(float(d.fixed_rmse_pp.mean()), 3), round(float(d.fixed_rmse_pp.median()), 3))
        == (0.597, 0.468),
        "Table 7",
    )
    raw = counts(d.kappa1, d.kappa2, d.theta)
    check(raw == (38, int(d.speed_bound.sum()), int(d.short_half_life.sum())), "Speed flags")
    macros = dict(zip(KEYS, (*raw, f"{d.rmse_pp.mean():.3f}"), strict=True))
    tex = "".join("\\newcommand{\\" + key + "}{" + str(val) + "}\n" for key, val in macros.items())
    tol = source["tolerance_pp"]
    report = note(d, fits, earlier, macros, tol)
    results = dict(
        fits=fits,
        fields=u.FIELDS,
        solver=source["solver"],
        margin=u.MARGIN,
        bounds=dict(kappa1=[0.05, 30], kappa2=["max(beta, 0) + margin", 30]),
        tolerance_pp=tol,
        comparison_tolerance_pp=u.TOL,
        meshes=u.fd.MESHES,
        macros=macros,
        inputs=manifest,
        report_sha256=u.core.digest(Path(__file__)),
        prior_panel_sha256=u.core.digest(EARLY),
    )
    u.write(HERE / "fits.json", results)
    d.to_csv(HERE / "summary.csv", index=False, lineterminator="\n")
    for name, body in (("macros.tex", tex), ("REPORT.md", report)):
        (HERE / name).write_text(body, encoding="utf-8", newline="\n")
    saved = read(HERE / "fits.json")
    check(set(saved["fits"]) == set(full), "Output keys")
    with (HERE / "summary.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 38 and len(set(v["market"] for v in rows)) == 38, "CSV keys")
    for row in rows:
        z = saved["fits"][row["market"] + "/Quadratic"]
        for field in (*u.FIELDS, "rmse_pp", "speed", "half_life_days", "reference_gap_pp"):
            check(
                float(row[field]) == (z["parameters"][field] if field in u.FIELDS else z[field]),
                field,
            )
    check((HERE / "macros.tex").read_text(encoding="utf8") == tex, "Macro check")
    print(tex, flush=True)
    check(
        d.k2_ok.all() and (d.reference_gap_pp <= tol).all() and d["shape"].all(),
        "See REPORT.md for exceptions",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--check-progress",
        action="store_true",
        help="Audit only completed fits without writing results",
    )
    args = parser.parse_args()
    generate(args.workers, args.check_progress)
